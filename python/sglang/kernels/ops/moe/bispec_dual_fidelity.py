# SPDX-License-Identifier: Apache-2.0
"""BiSpec dual-fidelity MoE weight encoding (8+4+COO) and narrow/full kernels.

Exposes two execution views over one resident ~1.5-byte/param weight copy:
- Narrow view: reads only the 1-byte FP8 E4M3FN fast plane via 2-kernel fused Gate+Up+SiLU
  and atomic-add W2 (Hopper 3D TMA + swap_ab FP8 WGMMA on SM90+, portable Triton fallback
  on <SM90; W8A8 on SM89+, W8A16 on SM80).
- Full view: supports 0-bit-mismatch load-time BF16 codec reconstruction with two execution
  modes:
  - ``coo_mode=1``: unconditional pre-dot BF16 tile restoration before ``tl.dot`` (never
    enters fast-band post-loop Band-COO or Split-K).
  - ``coo_mode=2`` (default): zeros exceptional dense slots (eliminating approximate-operand
    multiplication/overflow) and on eligible SM89+ fast-band kernels sums dense products
    across K (Hopper 3D TMA + swap_ab WGMMA on SM90+, including FP64-accumulated Split-K
    for ``M <= 8``: ``(4, 2)`` for ``M <= 6`` and W13 ``sk=2`` + W2 fast-band for
    ``7 <= M <= 8``, with pointer fallback on SM89/ROCm) before adding exact BF16 Band-COO
    products, with selective dense-vs-COO cancellation, Split-K tile-level cancellation
    (each ``SUB_K`` BF16 ``tl.dot`` produces a standalone FP32 tile product accumulated in
    53-bit FP64 across tiles and splits — distinct from chained FP32 ``acc=acc`` in
    non-Split-K fast-band — while summing pre-cancellation ``|tile_dot * scale|`` in FP32
    and checking against ``2^24 * (1 - 2^-16)`` in the reducers so every channel with
    exact ``sum(|tile_dot * scale|) > 2^24 * |dense_sum|`` triggers ordered FP32 repair,
    bounding unrepaired Split-K reduction rounding relative to exact summation of the
    ``K / SUB_K <= 64`` FP32 tile products to ``<= (K / SUB_K) * 2^-29 <= 2^-23``,
    ``< 2^-15`` BF16 ULP), and high-scale underflow repair. Intra-dense cancellation across
    K tiles follows dense K-sum order rather than per-``SUB_K`` interleaved order (use
    ``coo_mode=1`` when strict pre-dot tile restoration is required), falling back to
    ``coo_mode=1`` pre-dot restoration on SM80/SM86, subfloor columns, or ``> 64`` K-tiles.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

import msgspec
import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA_DESC = True
except ImportError:
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_TMA_DESC = False

from sglang.kernels.ops.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_align import (
    moe_align_block_size as jit_moe_align_block_size,
)
from sglang.kernels.ops.moe.moe_align import (
    moe_align_single_cta,
    select_single_cta_threads,
)
from sglang.kernels.ops.moe.moe_align_small_numel import (
    SMALL_NUMEL_LIMIT,
    moe_align_small_numel,
)

_FP8_DOT_CAP_CACHE: dict[int, bool] = {}
_SM80_ARCH_CACHE: dict[int, bool] = {}
_SM_MAJOR_CACHE: dict[int, int] = {}
_NATIVE_CAST_OK_CACHE: dict[tuple[str, str], bool] = {}
_CUDA_DEFAULT_MAX_BUCKETS = 1024
_FAST_BAND_MAX_REPAIR_LIST = 256
_SPLITK_REPAIR_CTAS = 64
# With 53-bit FP64 Split-K tile & partial accumulation, pre-cancellation FP32
# tile-level |tile_dot * scale| tracking summed across all K / SUB_K <= 64 tiles,
# and conservative producer-side flagging of FP32 magnitude rescaling underflow
# (< 2^-126, ensuring every non-flagged nonzero magnitude has full 24-bit FP32
# precision), comparing against 2^24 * (1 - 2^-16) = 16776960.0 absorbs up to 65
# FP32 magnitude roundings ((1 - 65 * 2^-24) > (1 - 2^-16)), guaranteeing every
# channel with exact sum(|tile_dot * scale|) > 2^24 * |dense_sum| triggers ordered
# FP32 repair while bounding unrepaired FP64 split-reduction rounding (relative to
# exact summation of the K / SUB_K FP32 tile products) to
# <= (K / SUB_K) * 2^-53 * 2^24 <= 2^-23 (<= 1 FP32 ULP, < 2^-15 BF16 ULP) with
# zero false triggers on real model weights.
_SPLITK_DENSE_CANCEL_THRESHOLD = 16777216.0
_SPLITK_DENSE_CANCEL_GUARD = _SPLITK_DENSE_CANCEL_THRESHOLD * (1.0 - (2.0**-16))
_REPAIR_SCRATCH_CACHE_MAX = 64
_REPAIR_SCRATCH_CACHE: OrderedDict[
    tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = OrderedDict()


class DualPlane8p4TileCOO(msgspec.Struct):
    """Lossless dual-plane 8+4+COO representation of [E, N, K] BF16 MoE weights."""

    plane_a: torch.Tensor
    plane_b: torch.Tensor
    scale_row: torch.Tensor
    kshift_row: torch.Tensor
    half_block: int
    bn_tile: int
    sub_k: int
    tile_kmask: Optional[torch.Tensor]
    tile_offsets: torch.Tensor
    exc_dndk: torch.Tensor
    exc_orig_i16: torch.Tensor
    subfloor_u15: int
    stats: dict[str, Any]
    num_exceptions: int = 0
    max_row_tile_exc: int = 0
    tma_pa: Any = None
    tma_pb: Any = None
    band_offsets: Optional[torch.Tensor] = None
    band_dngk: Optional[torch.Tensor] = None


def clear_bispec_tma_desc_cache() -> None:
    """Drop cached eager repair scratch buffers (descriptors are no longer globally cached)."""
    _REPAIR_SCRATCH_CACHE.clear()


def _get_repair_scratch(
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return pre-zeroed (bad_cnt[4], bad_list1, bad_list2) without eager memsets.

    Every repair kernel self-zeros its counter slot before returning whenever it
    runs, so a per-(device, stream) entry stays zeroed across FIFO eager calls
    with zero cross-stream aliasing. During CUDA-graph capture, each capture
    allocates graph-owned scratch so independent graphs never share mutable
    repair state when replayed concurrently.
    """
    dev_idx = _resolve_device_index(dev)
    if dev_idx is None or torch.cuda.is_current_stream_capturing():
        return (
            torch.zeros((4,), dtype=torch.int32, device=dev),
            torch.empty((_FAST_BAND_MAX_REPAIR_LIST,), dtype=torch.int64, device=dev),
            torch.empty((_FAST_BAND_MAX_REPAIR_LIST,), dtype=torch.int64, device=dev),
        )
    stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
    key = (dev_idx, stream_id)
    entry = _REPAIR_SCRATCH_CACHE.get(key)
    if entry is not None:
        _REPAIR_SCRATCH_CACHE.move_to_end(key)
        return entry
    entry = (
        torch.zeros((4,), dtype=torch.int32, device=dev),
        torch.empty((_FAST_BAND_MAX_REPAIR_LIST,), dtype=torch.int64, device=dev),
        torch.empty((_FAST_BAND_MAX_REPAIR_LIST,), dtype=torch.int64, device=dev),
    )
    _REPAIR_SCRATCH_CACHE[key] = entry
    _REPAIR_SCRATCH_CACHE.move_to_end(key)
    if len(_REPAIR_SCRATCH_CACHE) > _REPAIR_SCRATCH_CACHE_MAX:
        _REPAIR_SCRATCH_CACHE.popitem(last=False)
    return entry


def _maybe_build_tma_3d(t: torch.Tensor, bn: int, sub_k: int) -> Any:
    if not _HAS_TMA_DESC or not t.is_cuda or torch.version.hip is not None:
        return None
    dev_idx = _resolve_device_index(t.device)
    if dev_idx is None:
        return None
    sm_major = _SM_MAJOR_CACHE.get(dev_idx)
    if sm_major is None:
        sm_major = torch.cuda.get_device_capability(dev_idx)[0]
        _SM_MAJOR_CACHE[dev_idx] = sm_major
    if sm_major not in (9, 10):
        return None
    elem_bytes = t.element_size()
    if (
        not t.is_contiguous()
        or t.ndim != 3
        or (t.data_ptr() % 16 != 0)
        or (t.shape[1] % bn != 0)
        or (t.shape[2] % sub_k != 0)
        or ((sub_k * elem_bytes) < 16)
        or ((t.stride(1) * elem_bytes) % 16 != 0)
        or ((t.stride(0) * elem_bytes) % 16 != 0)
    ):
        return None
    try:
        return TensorDescriptor(t, list(t.shape), list(t.stride()), [1, bn, sub_k])
    except (RuntimeError, TypeError, ValueError):
        return None


def compute_resident_packed_bytes(*packed_objs: DualPlane8p4TileCOO) -> int:
    """Compute deduplicated storage bytes across all live tensors in packed projections."""
    seen: dict[tuple[str, int], int] = {}

    def _visit(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            key = (str(obj.device), int(storage.data_ptr()))
            if key not in seen:
                seen[key] = int(storage.nbytes())
        elif isinstance(obj, DualPlane8p4TileCOO):
            for fname in obj.__struct_fields__:
                if fname not in ("stats", "tma_pa", "tma_pb"):
                    _visit(getattr(obj, fname))
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _visit(item)
        elif isinstance(obj, dict):
            for val in obj.values():
                _visit(val)

    for p in packed_objs:
        _visit(p)
    return sum(seen.values())


@triton.jit
def _u8_e4m3_to_bf16_i16(u8_val):
    u = u8_val.to(tl.int32) & 0xFF
    sign = (u & 0x80) << 8
    mag = u & 0x7F
    exp4 = mag >> 3
    man3 = mag & 0x07
    norm_bits = sign | ((mag << 4) + 0x3C00)
    sub_mag = tl.where(
        man3 >= 4,
        0x3C00 | ((man3 & 3) << 5),
        tl.where(
            man3 >= 2,
            0x3B80 | ((man3 & 1) << 6),
            tl.where(man3 == 1, 0x3B00, 0),
        ),
    )
    sub_bits = sign | sub_mag
    nan_bits = sign | 0x7FC0
    bits = tl.where(mag == 0x7F, nan_bits, tl.where(exp4 == 0, sub_bits, norm_bits))
    return bits.to(tl.int16)


@triton.jit
def _u8_e4m3_to_bf16(u8_val):
    return _u8_e4m3_to_bf16_i16(u8_val).to(tl.bfloat16, bitcast=True)


def _resolve_device_index(device: torch.device | str | int | None = None) -> int | None:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.cuda.current_device() if torch.cuda.is_initialized() else 0
    if isinstance(device, int):
        return device
    dev = torch.device(device) if isinstance(device, str) else device
    if dev.type != "cuda":
        return None
    if dev.index is not None:
        return dev.index
    return torch.cuda.current_device() if torch.cuda.is_initialized() else 0


def supports_native_fp8_dot(device: torch.device | str | int | None = None) -> bool:
    idx = _resolve_device_index(device)
    if idx is None:
        return False
    cached = _FP8_DOT_CAP_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) >= (8, 9)
        _FP8_DOT_CAP_CACHE[idx] = cached
    return cached


def needs_u8_e4m3_ptr(device: torch.device | str | int | None = None) -> bool:
    return not supports_native_fp8_dot(device)


def is_sm80_or_below(device: torch.device | str | int | None = None) -> bool:
    idx = _resolve_device_index(device)
    if idx is None:
        return False
    cached = _SM80_ARCH_CACHE.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_capability(idx) < (9, 0)
        _SM80_ARCH_CACHE[idx] = cached
    return cached


def _bitwise_bf16_to_fp8_e4m3(t: torch.Tensor) -> torch.Tensor:
    u = t.view(torch.int16).to(torch.int32) & 0xFFFF
    sign = (u >> 8) & 0x80
    exp_b = (u >> 7) & 0xFF
    man_b = u & 0x7F

    is_nan_or_inf = exp_b == 0xFF
    rem = man_b & 0x0F
    lsb = (man_b >> 4) & 1
    round_up = (rem > 8) | ((rem == 8) & (lsb != 0))
    mag_norm = ((exp_b - 120) << 3) + (man_b >> 4) + round_up.to(torch.int32)

    sh = torch.clamp(125 - exp_b, 0, 15)
    sig = torch.where(exp_b == 0, 0, 0x80 | man_b)
    q_sub = sig >> sh
    rem_sub = sig & ((1 << sh) - 1)
    half_sub = 1 << torch.clamp(sh - 1, 0, 15)
    ru_sub = (sh > 0) & (
        (rem_sub > half_sub) | ((rem_sub == half_sub) & ((q_sub & 1) != 0))
    )
    mag_sub = q_sub + ru_sub.to(torch.int32)

    mag = torch.where(exp_b >= 121, mag_norm, mag_sub)
    mag = torch.where(exp_b < 117, 0, mag)
    mag = torch.where(is_nan_or_inf | (exp_b > 135) | (mag >= 0x7F), 0x7F, mag)
    return (sign | mag).to(torch.uint8).view(torch.float8_e4m3fn)


def _bitwise_fp32_to_fp8_e4m3(t: torch.Tensor) -> torch.Tensor:
    u = t.view(torch.int32)
    sign = (u >> 24) & 0x80
    exp_b = (u >> 23) & 0xFF
    man_b = u & 0x7FFFFF

    is_nan_or_inf = exp_b == 0xFF
    rem = man_b & 0xFFFFF
    lsb = (man_b >> 20) & 1
    round_up = (rem > 0x80000) | ((rem == 0x80000) & (lsb != 0))
    mag_norm = ((exp_b - 120) << 3) + (man_b >> 20) + round_up.to(torch.int32)

    sh = torch.clamp(141 - exp_b, 0, 30)
    sig = torch.where(exp_b == 0, 0, 0x800000 | man_b)
    q_sub = sig >> sh
    rem_sub = sig & ((1 << sh) - 1)
    half_sub = 1 << torch.clamp(sh - 1, 0, 30)
    ru_sub = (sh > 0) & (
        (rem_sub > half_sub) | ((rem_sub == half_sub) & ((q_sub & 1) != 0))
    )
    mag_sub = q_sub + ru_sub.to(torch.int32)

    mag = torch.where(exp_b >= 121, mag_norm, mag_sub)
    mag = torch.where(exp_b < 117, 0, mag)
    mag = torch.where(is_nan_or_inf | (exp_b > 135) | (mag >= 0x7F), 0x7F, mag)
    return (sign | mag).to(torch.uint8).view(torch.float8_e4m3fn)


def _bitwise_fp8_e4m3_to_bf16(t: torch.Tensor) -> torch.Tensor:
    u8 = t.view(torch.uint8) if t.dtype == torch.float8_e4m3fn else t
    u = u8.to(torch.int32) & 0xFF
    sign = (u & 0x80) << 8
    mag = u & 0x7F
    exp4 = mag >> 3
    man3 = mag & 0x07
    norm_bits = sign | ((mag << 4) + 0x3C00)
    sub_val = torch.where(
        man3 >= 4,
        0x3C00 | ((man3 & 3) << 5),
        torch.where(
            man3 >= 2,
            0x3B80 | ((man3 & 1) << 6),
            torch.where(man3 == 1, 0x3B00, 0),
        ),
    )
    sub_bits = sign | sub_val
    nan_bits = sign | 0x7FC0
    bits = torch.where(
        mag == 0x7F, nan_bits, torch.where(exp4 == 0, sub_bits, norm_bits)
    )
    return bits.to(torch.int16).view(torch.bfloat16)


def safe_bf16_to_fp8_e4m3(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float8_e4m3fn:
        return t
    key = (t.device.type, str(t.dtype))
    if _NATIVE_CAST_OK_CACHE.get(key, True):
        try:
            out = t.to(torch.float8_e4m3fn)
            _NATIVE_CAST_OK_CACHE[key] = True
            return out
        except (RuntimeError, TypeError, NotImplementedError):
            _NATIVE_CAST_OK_CACHE[key] = False
    if t.dtype == torch.bfloat16:
        return _bitwise_bf16_to_fp8_e4m3(t)
    if t.dtype == torch.float32:
        return _bitwise_fp32_to_fp8_e4m3(t)
    return _bitwise_fp32_to_fp8_e4m3(t.float())


def safe_fp8_e4m3_to_bf16(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t
    if t.dtype == torch.uint8:
        return _bitwise_fp8_e4m3_to_bf16(t)
    key = (t.device.type, "fp8_to_bf16")
    if _NATIVE_CAST_OK_CACHE.get(key, True):
        try:
            out = t.to(torch.bfloat16)
            _NATIVE_CAST_OK_CACHE[key] = True
            return out
        except (RuntimeError, TypeError, NotImplementedError):
            _NATIVE_CAST_OK_CACHE[key] = False
    return _bitwise_fp8_e4m3_to_bf16(t)


def _resolve_half_block(k_dim: int, half_block: int | None = None) -> int:
    if k_dim <= 0 or k_dim % 64 != 0:
        raise ValueError(f"K={k_dim} must be positive and divisible by 64")
    if half_block is None:
        return 64 if (k_dim % 128 == 0) else 32
    if half_block not in (32, 64, 128):
        raise ValueError(f"half_block must be in (32, 64, 128), got {half_block}")
    blk = 2 * half_block
    if k_dim % blk != 0:
        raise ValueError(f"K={k_dim} must be divisible by {blk}")
    return half_block


def _canonical_full_tiles(n_dim: int, k_dim: int, hb: int) -> tuple[int, int]:
    bn_tile = 64 if (n_dim % 64 == 0) else 32
    if hb >= 64 and k_dim % 128 == 0 and (k_dim // 64) <= 64:
        sub_k = 64
    elif hb >= 128 and k_dim % 256 == 0:
        sub_k = 128
    else:
        sub_k = 32
    return bn_tile, sub_k


@torch.no_grad()
def detect_subfloor_columns(
    w_bf16: torch.Tensor,
    *,
    min_subfloor_frac: float = 0.0005,
) -> tuple[int, Optional[torch.Tensor]]:
    if w_bf16.dtype != torch.bfloat16 or w_bf16.ndim != 3:
        return 0, None
    _, n_dim, _ = w_bf16.shape
    if n_dim >= 32:
        sample_mag = w_bf16[:, :8, :].view(torch.int16).to(torch.int32) & 0x7FFF
        sample_tiny = int(((sample_mag > 0) & (sample_mag < (96 << 7))).sum().item())
        if sample_tiny < int(sample_mag.numel() * (min_subfloor_frac * 0.5)):
            return 0, None
    mag = w_bf16.view(torch.int16).to(torch.int32) & 0x7FFF
    is_tiny = (mag > 0) & (mag < (96 << 7))
    if int(is_tiny.sum().item()) < int(w_bf16.numel() * min_subfloor_frac):
        return 0, None

    hist = torch.bincount(mag[is_tiny], minlength=32768)
    dom_code = int(torch.argmax(hist).item())
    if int(hist[dom_code].item()) < int(w_bf16.numel() * min_subfloor_frac):
        return 0, None

    col_mask = (mag == dom_code).float().mean(dim=1) > 0.95
    if not bool(col_mask.any().item()):
        return 0, None
    return dom_code, col_mask


@torch.no_grad()
def pack_bf16_to_8p4_coo(
    w_bf16: torch.Tensor,
    *,
    half_block: int | None = None,
) -> DualPlane8p4TileCOO:
    """Encode [E, N, K] BF16 expert weights into lossless 8+4+COO dual planes."""
    if w_bf16.dtype != torch.bfloat16 or w_bf16.ndim != 3:
        raise ValueError("pack_bf16_to_8p4_coo requires a 3D BF16 tensor [E, N, K]")
    num_experts, n_dim, k_dim = w_bf16.shape
    if num_experts <= 0 or n_dim <= 0 or n_dim % 32 != 0:
        raise ValueError(
            f"Expected E > 0 and N divisible by 32, got shape={tuple(w_bf16.shape)}"
        )
    hb = _resolve_half_block(k_dim, half_block)
    bn_tile, sub_k = _canonical_full_tiles(n_dim, k_dim, hb)
    blk = 2 * hb
    nb = k_dim // blk
    num_pn = n_dim // bn_tile
    num_pk = k_dim // sub_k
    dev = w_bf16.device

    subfloor_u15, col_mask = detect_subfloor_columns(w_bf16)
    has_subfloor = subfloor_u15 > 0 and col_mask is not None

    plane_a = torch.empty(
        (num_experts, n_dim, k_dim), dtype=torch.float8_e4m3fn, device=dev
    )
    plane_b = torch.empty(
        (num_experts, n_dim, k_dim // 2), dtype=torch.uint8, device=dev
    )
    scale_row = torch.empty((num_experts, n_dim), dtype=torch.float32, device=dev)
    kshift_row = torch.empty((num_experts, n_dim), dtype=torch.int16, device=dev)

    all_ge: list[torch.Tensor] = []
    all_cn: list[torch.Tensor] = []
    all_ck: list[torch.Tensor] = []
    all_orig_i16: list[torch.Tensor] = []
    total_exc = 0
    build_fast_row_coo = (
        (not has_subfloor) and (hb == sub_k) and (num_pk <= 64) and (k_dim < 32767)
    )

    e_step = 16
    for e0 in range(0, num_experts, e_step):
        e1 = min(num_experts, e0 + e_step)
        ec = e1 - e0
        w_chunk = w_bf16[e0:e1]
        if not bool(torch.isfinite(w_chunk).all().item()):
            raise ValueError("NaN or Inf detected in BF16 expert weights")

        orig_i16 = w_chunk.view(torch.int16)
        orig_u16 = orig_i16.to(torch.int32) & 0xFFFF
        orig_sign_fp8 = ((orig_u16 >> 8) & 0x80).to(torch.uint8)
        if has_subfloor and col_mask is not None:
            cm_col = col_mask[e0:e1].unsqueeze(1).expand(ec, n_dim, k_dim)
            is_sub_elem = cm_col & ((orig_u16 & 0x7FFF) == int(subfloor_u15))
        else:
            is_sub_elem = torch.zeros((ec, n_dim, k_dim), dtype=torch.bool, device=dev)

        wf_abs = w_chunk.float().abs()
        wf_active = torch.where(is_sub_elem, torch.zeros_like(wf_abs), wf_abs)
        amax = wf_active.amax(dim=-1)
        amax = torch.where(amax > 0.0, amax, wf_abs.amax(dim=-1))

        # Clamp upper exponent to 120 so max finite BF16 (~3.39e38 / 2^120 = 255.0)
        # stays <= 416 (< E4M3FN max 448) and plane_a never contains FP8 NaN (0x7F).
        pos = amax > 0.0
        k_exp = (
            torch.where(
                pos,
                torch.ceil(torch.log2(torch.clamp(amax, min=1e-38) / 416.0)),
                torch.zeros_like(amax),
            )
            .clamp(-118, 120)
            .to(torch.int32)
        )
        s_rn = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), k_exp)
        scale_row[e0:e1].copy_(s_rn)
        ks_i16 = (k_exp << 7).to(torch.int16)
        kshift_row[e0:e1].copy_(ks_i16)

        inv_s = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), -k_exp)
        wu = (w_chunk.float() * inv_s.unsqueeze(-1)).to(torch.bfloat16)
        wu_orig_i16 = wu.view(torch.int16)

        u_w = wu_orig_i16.to(torch.int32) & 0xFFFF
        sign_w = u_w & 0x8000
        mag_w = u_w & 0x7FFF
        mag_r = (mag_w + 8) & 0x7FF0
        w_a_target = (sign_w | mag_r).to(torch.int16).view(torch.bfloat16)
        pa_c = safe_bf16_to_fp8_e4m3(w_a_target)
        pa_u8 = torch.where(is_sub_elem, orig_sign_fp8, pa_c.view(torch.uint8))
        # Defensive clamp against any FP8 NaN code (0x7F / 0xFF).
        pa_u8 = torch.where((pa_u8 & 0x7F) == 0x7F, pa_u8 & 0xFE, pa_u8)
        pa_c = pa_u8.view(torch.float8_e4m3fn)

        pa_bf16 = safe_fp8_e4m3_to_bf16(pa_c)
        pa_i16 = pa_bf16.view(torch.int16)
        u_pa = pa_i16.to(torch.int32) & 0xFFFF
        sign_pa = u_pa & 0x8000
        mag_pa = u_pa & 0x7FFF
        valid_diff = (~is_sub_elem) & (mag_pa != 0) & (sign_w == sign_pa)
        diff = torch.where(
            is_sub_elem,
            torch.ones_like(u_w),
            torch.where(valid_diff, mag_w - mag_pa, torch.zeros_like(u_w)),
        ).clamp(-8, 7)

        cand_mag = mag_pa + diff + ks_i16.to(torch.int32).unsqueeze(-1)
        valid_bf16 = (mag_pa != 0) & (cand_mag >= 0x0080) & (cand_mag < 0x7F80)
        bad_dense = (~is_sub_elem) & (mag_pa != 0) & (~valid_bf16)
        if bool(bad_dense.any().item()):
            pa_u8 = torch.where(bad_dense, orig_sign_fp8, pa_u8)
            diff = torch.where(bad_dense, torch.zeros_like(diff), diff)
            mag_pa = torch.where(bad_dense, torch.zeros_like(mag_pa), mag_pa)
            sign_pa = torch.where(bad_dense, orig_u16 & 0x8000, sign_pa)
            valid_bf16 = (mag_pa != 0) & (cand_mag >= 0x0080) & (cand_mag < 0x7F80)
        base_i16 = torch.where(valid_bf16, sign_pa | cand_mag, sign_pa).to(torch.int16)
        if has_subfloor:
            sub_i16 = (sign_pa | int(subfloor_u15)).to(torch.int16)
            base_i16 = torch.where((mag_pa == 0) & (diff == 1), sub_i16, base_i16)

        exc_mask = base_i16 != orig_i16
        n_exc_c = int(exc_mask.sum().item())
        total_exc += n_exc_c
        if n_exc_c > 0:
            pa_u8 = torch.where(exc_mask, orig_sign_fp8, pa_u8)
            diff = torch.where(exc_mask, torch.zeros_like(diff), diff)
            ce, cn, ck = torch.nonzero(exc_mask, as_tuple=True)
            all_ge.append(ce + e0)
            all_cn.append(cn)
            all_ck.append(ck)
            all_orig_i16.append(orig_i16[ce, cn, ck])

        plane_a[e0:e1].copy_(pa_u8.view(torch.float8_e4m3fn))
        nib_u4 = (diff & 0x0F).to(torch.uint8)
        nib_blk = nib_u4.view(ec, n_dim, nb, 2, hb)
        packed_nib = (nib_blk[:, :, :, 0, :] | (nib_blk[:, :, :, 1, :] << 4)).reshape(
            ec, n_dim, k_dim // 2
        )
        plane_b[e0:e1].copy_(packed_nib)

    num_row_bands = num_experts * num_pn
    num_tiles_total = num_row_bands * num_pk
    band_offsets: Optional[torch.Tensor] = None
    band_dngk: Optional[torch.Tensor] = None
    max_row_tile_exc = 0
    if total_exc > 0:
        ge_all = torch.cat(all_ge, dim=0)
        cn_all = torch.cat(all_cn, dim=0)
        ck_all = torch.cat(all_ck, dim=0)
        orig_all = torch.cat(all_orig_i16, dim=0)

        row_band = (ge_all * num_pn + (cn_all // bn_tile)).to(torch.int64)
        flat_tile = (row_band * num_pk + (ck_all // sub_k)).to(torch.int64)
        order = torch.argsort(flat_tile, stable=True)
        tile_cnt = torch.bincount(flat_tile[order], minlength=num_tiles_total).to(
            torch.int32
        )
        tile_offsets = torch.zeros(
            (num_tiles_total + 1,), dtype=torch.int32, device=dev
        )
        tile_offsets[1:] = torch.cumsum(tile_cnt, dim=0, dtype=torch.int32)
        exc_dndk = (
            (((cn_all[order] % bn_tile) << 16) | (ck_all[order] % sub_k))
            .to(torch.int32)
            .contiguous()
        )
        exc_orig_i16 = orig_all[order].contiguous()
        if num_pk <= 64:
            tile_has_exc = (tile_cnt.view(num_experts, num_pn, num_pk) > 0).to(
                torch.int64
            )
            shifts = torch.arange(num_pk, dtype=torch.int64, device=dev)
            tile_kmask = (
                (tile_has_exc << shifts[None, None, :]).sum(dim=-1).contiguous()
            )
        else:
            tile_kmask = None

        if build_fast_row_coo:
            band_offsets = tile_offsets[0::num_pk].contiguous()
            band_dngk = (
                (((cn_all[order] % bn_tile) << 16) | ck_all[order])
                .to(torch.int32)
                .contiguous()
            )
            flat_rt = (
                ge_all.to(torch.int64) * n_dim + cn_all.to(torch.int64)
            ) * num_pk + torch.div(ck_all, sub_k, rounding_mode="floor").to(torch.int64)
            # Chunk loop iterates ascending expert ranges and torch.nonzero emits
            # lexicographically sorted (ce, cn, ck), so flat_rt is already non-decreasing.
            _, rt_counts = torch.unique_consecutive(flat_rt, return_counts=True)
            max_row_tile_exc = (
                int(rt_counts.max().item()) if rt_counts.numel() > 0 else 0
            )
    else:
        tile_offsets = torch.zeros(
            (num_tiles_total + 1,), dtype=torch.int32, device=dev
        )
        exc_dndk = torch.zeros((0,), dtype=torch.int32, device=dev)
        exc_orig_i16 = torch.zeros((0,), dtype=torch.int16, device=dev)
        tile_kmask = (
            torch.zeros((num_experts, num_pn), dtype=torch.int64, device=dev)
            if num_pk <= 64
            else None
        )
        if build_fast_row_coo:
            band_offsets = torch.zeros(
                (num_row_bands + 1,), dtype=torch.int32, device=dev
            )
            band_dngk = torch.zeros((0,), dtype=torch.int32, device=dev)

    tma_pa = (
        _maybe_build_tma_3d(plane_a, bn_tile, sub_k)
        if (not has_subfloor and hb == sub_k)
        else None
    )
    tma_pb = (
        _maybe_build_tma_3d(plane_b, bn_tile, sub_k) if (tma_pa is not None) else None
    )
    if tma_pb is None:
        tma_pa = None

    packed = DualPlane8p4TileCOO(
        plane_a=plane_a,
        plane_b=plane_b,
        scale_row=scale_row,
        kshift_row=kshift_row,
        half_block=hb,
        bn_tile=bn_tile,
        sub_k=sub_k,
        tile_kmask=tile_kmask,
        tile_offsets=tile_offsets,
        exc_dndk=exc_dndk,
        exc_orig_i16=exc_orig_i16,
        subfloor_u15=int(subfloor_u15),
        stats={},
        num_exceptions=int(total_exc),
        max_row_tile_exc=max_row_tile_exc,
        tma_pa=tma_pa,
        tma_pb=tma_pb,
        band_offsets=band_offsets,
        band_dngk=band_dngk,
    )

    # Verify 100% bit-exact reconstruction across all elements in chunks.
    mismatches = 0
    for e0 in range(0, num_experts, e_step):
        e1 = min(num_experts, e0 + e_step)
        rec_chunk = _reconstruct_bf16_slice(packed, e0, e1)
        mismatches += int(
            (rec_chunk.view(torch.int16) != w_bf16[e0:e1].view(torch.int16))
            .sum()
            .item()
        )
    if mismatches != 0:
        raise RuntimeError(
            f"8+4+COO roundtrip audit failed with {mismatches} bit mismatches"
        )

    bf16_bytes = int(w_bf16.numel() * 2)
    resident_bytes = compute_resident_packed_bytes(packed)
    logical_packed_bytes = int(
        plane_a.numel()
        + plane_b.numel()
        + kshift_row.numel() * 2
        + tile_offsets.numel() * 4
        + total_exc * 6
    )
    packed.stats = {
        "shape": [num_experts, n_dim, k_dim],
        "numel": int(w_bf16.numel()),
        "exception_count": int(total_exc),
        "exception_pct": 100.0 * total_exc / w_bf16.numel(),
        "subfloor_u15": int(subfloor_u15),
        "subfloor_cols": int(col_mask.sum().item()) if col_mask is not None else 0,
        "bit_mismatches_after_coo": 0,
        "bf16_bytes": bf16_bytes,
        "logical_packed_bytes": logical_packed_bytes,
        "resident_packed_bytes": resident_bytes,
        "total_packed_bytes": resident_bytes,
        "compression_saving_pct": 100.0 * (1.0 - resident_bytes / bf16_bytes),
    }
    return packed


@torch.no_grad()
def _reconstruct_bf16_slice(
    packed: DualPlane8p4TileCOO, e0: int, e1: int
) -> torch.Tensor:
    pa = packed.plane_a[e0:e1]
    pb = packed.plane_b[e0:e1]
    ec, n_dim, k_dim = pa.shape
    hb = packed.half_block
    nb = k_dim // (2 * hb)
    dev = pa.device

    pb_blk = pb.view(ec, n_dim, nb, hb).to(torch.int32)
    nib_lo = (pb_blk << 28) >> 28
    nib_hi = (pb_blk << 24) >> 28
    diff = torch.stack([nib_lo, nib_hi], dim=3).reshape(ec, n_dim, k_dim)

    pa_i16 = safe_fp8_e4m3_to_bf16(pa).view(torch.int16)
    ks = packed.kshift_row[e0:e1]
    u_pa = pa_i16.to(torch.int32) & 0xFFFF
    sign_pa = u_pa & 0x8000
    mag_pa = u_pa & 0x7FFF
    cand_mag = mag_pa + diff + ks.to(torch.int32).unsqueeze(-1)
    valid_bf16 = (mag_pa != 0) & (cand_mag >= 0x0080) & (cand_mag < 0x7F80)
    rec_i16 = (
        torch.where(valid_bf16, sign_pa | cand_mag, sign_pa).to(torch.int16).clone()
    )
    if packed.subfloor_u15 > 0:
        sub_i16 = (sign_pa | packed.subfloor_u15).to(torch.int16)
        rec_i16 = torch.where((mag_pa == 0) & (diff == 1), sub_i16, rec_i16)

    num_pn = n_dim // packed.bn_tile
    num_pk = k_dim // packed.sub_k
    tiles_per_e = num_pn * num_pk
    t_start = e0 * tiles_per_e
    t_end = e1 * tiles_per_e
    off_slice = packed.tile_offsets[t_start : t_end + 1]
    base_exc = int(off_slice[0].item())
    end_exc = int(off_slice[-1].item())
    if end_exc > base_exc:
        counts = off_slice[1:] - off_slice[:-1]
        local_tile_ids = torch.repeat_interleave(
            torch.arange(ec * tiles_per_e, device=dev, dtype=torch.int64),
            counts,
        )
        ce = local_tile_ids // tiles_per_e
        rem = local_tile_ids % tiles_per_e
        pn = rem // num_pk
        pk = rem % num_pk
        dndk = packed.exc_dndk[base_exc:end_exc].to(torch.int64)
        cn = pn * packed.bn_tile + (dndk >> 16)
        ck = pk * packed.sub_k + (dndk & 0xFFFF)
        rec_i16[ce, cn, ck] = packed.exc_orig_i16[base_exc:end_exc]

    return rec_i16.view(torch.bfloat16)


@torch.no_grad()
def reconstruct_bf16_from_8p4_coo(packed: DualPlane8p4TileCOO) -> torch.Tensor:
    """Reconstruct exact [E, N, K] BF16 weights from a DualPlane8p4TileCOO tensor."""
    return _reconstruct_bf16_slice(packed, 0, int(packed.plane_a.shape[0]))


def _align_moe_blocks(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    numel = topk_ids.numel()
    # SGLang's CUDA moe_align kernels use the +1-offset bucket convention:
    # bucket 0 holds filtered (-1) slots, and valid experts [0, num_experts)
    # map to buckets [1, num_experts].
    num_buckets = num_experts + 1
    if numel < num_buckets:
        max_num_tokens_padded = numel * block_size
    else:
        max_num_tokens_padded = numel + num_buckets * (block_size - 1)
    # Align output buffer length to 16 int32 elements for vectorized padding stores
    # and uniform 16-element Triton divisibility specialization.
    max_num_tokens_padded = ((max_num_tokens_padded + 15) // 16) * 16

    sorted_ids = torch.empty(
        (max_num_tokens_padded,), dtype=torch.int32, device=topk_ids.device
    )
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, block_size)
    expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=topk_ids.device
    )
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=topk_ids.device)

    single_cta_threads = select_single_cta_threads(
        numel,
        num_buckets,
        device_index=topk_ids.get_device(),
        sorted_ids_to_pad=max_num_tokens_padded,
        pairwise_available=True,
    )
    if single_cta_threads is not None:
        moe_align_single_cta(
            topk_ids,
            num_buckets,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            pad_sorted_token_ids=True,
            cta_threads=single_cta_threads,
        )
    elif numel <= SMALL_NUMEL_LIMIT and num_buckets <= _CUDA_DEFAULT_MAX_BUCKETS:
        moe_align_small_numel(
            topk_ids,
            num_buckets,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
    else:
        cumsum_buffer = torch.empty(
            (num_buckets + 1,), dtype=torch.int32, device=topk_ids.device
        )
        jit_moe_align_block_size(
            topk_ids.contiguous(),
            num_buckets,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
        )
    return sorted_ids, expert_ids, num_tokens_post_pad


@triton.jit
def _per_token_quant_fp8_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    num_rows,
    k_dim,
    sxm,
    sy_m,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    amax = 0.0
    for k0 in range(0, k_dim, BLOCK_K):
        offs = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = offs < k_dim
        xv = tl.load(x_ptr + row * sxm + offs, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    # Compute per-token FP8 scale directly without a 1e-12 floor or 1/scale
    # reciprocal overflow so tiny finite rows (e.g. 2^-60) quantize cleanly.
    has_nz = amax > 0.0
    scale_f32 = tl.where(has_nz, (amax.to(tl.float64) / 448.0).to(tl.float32), 0.0)
    valid_sc = scale_f32 > 0.0
    safe_scale_f64 = tl.where(valid_sc, scale_f32.to(tl.float64), 1.0)
    tl.store(s_ptr + row, scale_f32)
    for k0 in range(0, k_dim, BLOCK_K):
        offs = (k0 + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask = offs < k_dim
        xv = tl.load(x_ptr + row * sxm + offs, mask=mask, other=0.0).to(tl.float32)
        qv = tl.where(
            valid_sc, (xv.to(tl.float64) / safe_scale_f64).to(tl.float32), 0.0
        )
        yq = tl.maximum(tl.minimum(qv, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(y_ptr + row * sy_m + offs, yq, mask=mask)


_SGL_KERNEL_REDUCE_PROBED = False
_SGL_MOE_SUM_REDUCE = None
_SGL_KERNEL_QUANT_PROBED = False
_SGL_PER_TOKEN_QUANT_FP8 = None


def _resolve_sgl_moe_sum_reduce():
    global _SGL_KERNEL_REDUCE_PROBED, _SGL_MOE_SUM_REDUCE
    if not _SGL_KERNEL_REDUCE_PROBED:
        _SGL_KERNEL_REDUCE_PROBED = True
        try:
            import sgl_kernel

            _SGL_MOE_SUM_REDUCE = getattr(sgl_kernel, "moe_sum_reduce", None)
        except ImportError:
            _SGL_MOE_SUM_REDUCE = None
    return _SGL_MOE_SUM_REDUCE


def _resolve_sgl_per_token_quant_fp8():
    global _SGL_KERNEL_QUANT_PROBED, _SGL_PER_TOKEN_QUANT_FP8
    if not _SGL_KERNEL_QUANT_PROBED:
        _SGL_KERNEL_QUANT_PROBED = True
        try:
            import sgl_kernel

            _SGL_PER_TOKEN_QUANT_FP8 = getattr(
                sgl_kernel, "sgl_per_token_quant_fp8", None
            )
        except ImportError:
            _SGL_PER_TOKEN_QUANT_FP8 = None
    return _SGL_PER_TOKEN_QUANT_FP8


def _quant_per_token_fp8(
    x: torch.Tensor, q_out: torch.Tensor, sc_out: torch.Tensor
) -> None:
    x_c = x if x.is_contiguous() else x.contiguous()
    quant_fn = _resolve_sgl_per_token_quant_fp8()
    if (
        quant_fn is not None
        and x_c.is_cuda
        and (x_c.shape[1] % 4 == 0)
        and (x_c.data_ptr() % 8 == 0)
        and (q_out.data_ptr() % 4 == 0)
    ):
        quant_fn(x_c, q_out, sc_out)
        return
    num_rows, k_dim = x_c.shape
    _per_token_quant_fp8_kernel[(num_rows,)](
        x_c,
        q_out,
        sc_out.view(-1),
        num_rows,
        k_dim,
        x_c.stride(0),
        q_out.stride(0),
        BLOCK_K=1024,
        num_warps=4,
    )


@triton.jit
def _moe_sum_reduce_kernel(
    ic3_ptr,
    out_ptr,
    num_tokens,
    hidden_dim,
    s3m,
    s3k,
    s3n,
    stride_om,
    son,
    routed_scale,
    TOP_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)
    if pid_m >= num_tokens:
        return
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    mask_n = offs_n < hidden_dim
    acc = tl.zeros((BLOCK_N,), dtype=tl.float64)
    base = ic3_ptr + pid_m * s3m
    for k in tl.static_range(TOP_K):
        acc += tl.load(base + k * s3k + offs_n * s3n, mask=mask_n, other=0.0).to(
            tl.float64
        )
    if APPLY_SCALE:
        acc = acc * tl.full((), routed_scale, dtype=tl.float64)
    tl.store(
        out_ptr + pid_m * stride_om + offs_n * son,
        acc.to(tl.float32).to(tl.bfloat16),
        mask=mask_n,
    )


def _reduce_expert_partials(
    partials: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    routed_scaling_factor: Optional[float] = None,
) -> torch.Tensor:
    num_tokens, top_k, hidden_dim = partials.shape
    if out is None:
        out = torch.empty(
            (num_tokens, hidden_dim), dtype=torch.bfloat16, device=partials.device
        )
    if num_tokens == 0:
        return out
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    sum_reduce_fn = _resolve_sgl_moe_sum_reduce()
    if (
        sum_reduce_fn is not None
        and partials.dtype == out.dtype
        and partials.is_contiguous()
        and out.is_contiguous()
        and (partials.data_ptr() % 16 == 0)
        and (out.data_ptr() % 16 == 0)
    ):
        sum_reduce_fn(partials, out, scale)
        return out
    block_n = 256
    _moe_sum_reduce_kernel[(num_tokens, triton.cdiv(hidden_dim, block_n))](
        partials,
        out,
        num_tokens,
        hidden_dim,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        out.stride(0),
        out.stride(1),
        scale,
        TOP_K=top_k,
        BLOCK_N=block_n,
        APPLY_SCALE=(scale != 1.0),
        num_warps=4,
    )
    return out


@triton.jit
def _split_w8a16_row_scale(sa):
    """Factor any finite FP32 row scale into exact (sa_pre, sa_post_f64) with
    |sa_pre| in [1.0, 2.0) (or 0.0) and exact power-of-2 sa_post_f64 in FP64."""
    u = sa.to(tl.uint32, bitcast=True)
    is_zero = (u & 0x7FFFFFFF) == 0
    is_sub = (~is_zero) & ((u & 0x7F800000) == 0)
    sa_n = tl.where(is_sub, sa * 16777216.0, sa)
    u_n = sa_n.to(tl.uint32, bitcast=True)
    exp_raw = ((u_n >> 23) & 0xFF).to(tl.int32)
    exp_i32 = exp_raw - 127 - tl.where(is_sub, 24, 0)
    sa_pre = tl.where(
        is_zero,
        0.0,
        ((u_n & 0x807FFFFF) | 0x3F800000).to(tl.float32, bitcast=True),
    )
    sa_post_f64 = tl.where(
        is_zero,
        0.0,
        ((exp_i32.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True),
    )
    return sa_pre, sa_post_f64


@triton.jit
def _scale_fp8_narrow_acc_f64(acc, w_sc, a_sc):
    """Apply FP8 weight/activation scales in FP64 and preserve exact-zero dots."""
    scaled = acc.to(tl.float64) * (
        w_sc[:, None].to(tl.float64) * a_sc[None, :].to(tl.float64)
    )
    return tl.where(acc == 0.0, 0.0, scaled)


@triton.jit
def _silu_mul_f64_to_bf16(g_f64, u_f64):
    """Overflow-free FP64 SwiGLU: silu(g) * u -> BF16."""
    e_neg_abs = tl.exp(-tl.abs(g_f64))
    sig_g = tl.where(g_f64 >= 0.0, 1.0, e_neg_abs) / (1.0 + e_neg_abs)
    silu_g = tl.where(g_f64 == -float("inf"), 0.0, g_f64 * sig_g)
    return (silu_g * u_f64).to(tl.float32).to(tl.bfloat16)


@triton.jit
def _scale_fp8_narrow_w2_acc(acc, w_sc, a_sc, tw_f64):
    """Apply FP8 weight/activation/routing scales in FP64; zero acc or zero tw -> 0.0."""
    scaled = (
        acc.to(tl.float64)
        * (
            w_sc[:, None].to(tl.float64)
            * (a_sc[None, :].to(tl.float64) * tw_f64[None, :])
        )
    ).to(tl.float32)
    return tl.where((acc == 0.0) | (tw_f64[None, :] == 0.0), 0.0, scaled)


@triton.jit
def _apply_w2_routing_f64(acc, tw, routed_scale, APPLY_SCALE: tl.constexpr):
    """Combine routing weight & optional routed_scale in FP64 with exact zero guard."""
    tw_f64 = tw.to(tl.float64)
    if APPLY_SCALE:
        tw_f64 = tw_f64 * tl.full((), routed_scale, dtype=tl.float64)
    res = (acc.to(tl.float64) * tw_f64).to(tl.float32)
    return tl.where(tw_f64 == 0.0, 0.0, res)


@triton.jit
def _narrow_fp8_w13_silu_kernel(
    a_ptr,
    a_sc_ptr,
    pa_ptr,
    sa_row_ptr,
    ic2_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    i_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    swe,
    swn,
    swk,
    ssae,
    ssan,
    scm,
    scn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    TOP_K: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    num_pn = tl.cdiv(i_dim, BN)
    npg = GM * num_pn
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int64)
    if oe == -1:
        return

    n_g = pn * BN
    n_u = n_g + i_dim
    dn = tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    tok_idx = tok_slot // TOP_K
    a_base = a_ptr + tok_idx[:, None] * sam
    wg_base = pa_ptr + oe * swe + (n_g + dn)[:, None] * swn
    wu_base = pa_ptr + oe * swe + (n_u + dn)[:, None] * swn

    if EVEN_N:
        sa_g = tl.load(sa_row_ptr + oe * ssae + (n_g + dn) * ssan)
        sa_u = tl.load(sa_row_ptr + oe * ssae + (n_u + dn) * ssan)
    else:
        sa_g = tl.load(
            sa_row_ptr + oe * ssae + (n_g + dn) * ssan,
            mask=(n_g + dn) < i_dim,
            other=1.0,
        )
        sa_u = tl.load(
            sa_row_ptr + oe * ssae + (n_u + dn) * ssan,
            mask=(n_u + dn) < 2 * i_dim,
            other=1.0,
        )

    if USE_FP8_DOT:
        acc_g = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        sa_g_pre, sa_g_post = _split_w8a16_row_scale(sa_g)
        sa_u_pre, sa_u_post = _split_w8a16_row_scale(sa_u)
        acc_g_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_g_lo = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u_lo = tl.zeros((BN, BM), dtype=tl.float32)

    w_zero = 0.0 if USE_FP8_DOT else 0
    for k0 in range(0, k_dim, BK):
        if EVEN_K:
            a_t = tl.trans(
                tl.load(
                    a_base + (k0 + ok)[None, :] * sak,
                    mask=tm[:, None],
                    other=0.0,
                )
            )
        else:
            k_mask = (k0 + ok) < k_dim
            a_t = tl.trans(
                tl.load(
                    a_base + (k0 + ok)[None, :] * sak,
                    mask=tm[:, None] & k_mask[None, :],
                    other=0.0,
                )
            )
        if EVEN_N and EVEN_K:
            wg = tl.load(wg_base + (k0 + ok)[None, :] * swk)
            wu = tl.load(wu_base + (k0 + ok)[None, :] * swk)
        else:
            k_mask = (k0 + ok) < k_dim
            wg = tl.load(
                wg_base + (k0 + ok)[None, :] * swk,
                mask=((n_g + dn)[:, None] < i_dim) & k_mask[None, :],
                other=w_zero,
            )
            wu = tl.load(
                wu_base + (k0 + ok)[None, :] * swk,
                mask=((n_u + dn)[:, None] < 2 * i_dim) & k_mask[None, :],
                other=w_zero,
            )
        if USE_FP8_DOT:
            acc_g = tl.dot(wg, a_t, acc=acc_g, max_num_imprecise_acc=0)
            acc_u = tl.dot(wu, a_t, acc=acc_u, max_num_imprecise_acc=0)
        else:
            # Exponent-invariant W8A16: normalized weights in [2^-9, 896) and
            # two-band power-of-2 scaled activations (|a|>=1 by 2^-64, |a|<1 by
            # 2^+64) keep every dot term strictly inside normal FP32 [2^-78, 2^74).
            a_f32 = a_t.to(tl.float32)
            is_hi = tl.abs(a_f32) >= 1.0
            a_hi = tl.where(is_hi, a_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            a_lo = tl.where(is_hi, 0.0, a_f32 * 18446744073709551616.0).to(tl.bfloat16)
            wg_bf = (_u8_e4m3_to_bf16(wg).to(tl.float32) * sa_g_pre[:, None]).to(
                tl.bfloat16
            )
            wu_bf = (_u8_e4m3_to_bf16(wu).to(tl.float32) * sa_u_pre[:, None]).to(
                tl.bfloat16
            )
            acc_g_hi = tl.dot(wg_bf, a_hi, acc=acc_g_hi)
            acc_g_lo = tl.dot(wg_bf, a_lo, acc=acc_g_lo)
            acc_u_hi = tl.dot(wu_bf, a_hi, acc=acc_u_hi)
            acc_u_lo = tl.dot(wu_bf, a_lo, acc=acc_u_lo)

    if USE_FP8_DOT:
        a_sc = tl.load(a_sc_ptr + tok_idx, mask=tm, other=0.0)
        g_f64 = _scale_fp8_narrow_acc_f64(acc_g, sa_g, a_sc)
        u_f64 = _scale_fp8_narrow_acc_f64(acc_u, sa_u, a_sc)
    else:
        g_f64 = (
            acc_g_hi.to(tl.float64) * 18446744073709551616.0
            + acc_g_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_g_post[:, None]
        u_f64 = (
            acc_u_hi.to(tl.float64) * 18446744073709551616.0
            + acc_u_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_u_post[:, None]
    act_bf16 = tl.trans(_silu_mul_f64_to_bf16(g_f64, u_f64))
    tl.store(
        ic2_ptr + tok_slot[:, None] * scm + (n_g + dn)[None, :] * scn,
        act_bf16,
        mask=tm[:, None] if EVEN_N else (tm[:, None] & ((n_g + dn)[None, :] < i_dim)),
    )


@triton.jit
def _narrow_fp8_w2_kernel(
    a_ptr,
    a_sc_ptr,
    pa_ptr,
    sa_row_ptr,
    ic3_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    swe,
    swn,
    swk,
    ssae,
    ssan,
    scm,
    scn,
    routed_scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    ZERO_INACTIVE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    num_pn = tl.cdiv(n_dim, BN)
    npg = GM * num_pn
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int64)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    nm = on < n_dim
    if oe == -1:
        if ZERO_INACTIVE:
            z = tl.zeros((BM, BN), dtype=tl.float32)
            tl.store(
                ic3_ptr + tok_slot[:, None] * scm + on[None, :] * scn,
                z,
                mask=tm[:, None] if EVEN_N else (tm[:, None] & nm[None, :]),
            )
        return

    ok = tl.arange(0, BK).to(tl.int64)
    a_base = a_ptr + tok_slot[:, None] * sam
    w_base = pa_ptr + oe * swe + on[:, None] * swn
    sa_row = (
        tl.load(sa_row_ptr + oe * ssae + on * ssan)
        if EVEN_N
        else tl.load(sa_row_ptr + oe * ssae + on * ssan, mask=nm, other=1.0)
    )

    if USE_FP8_DOT:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        sa_pre, sa_post = _split_w8a16_row_scale(sa_row)
        acc_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_lo = tl.zeros((BN, BM), dtype=tl.float32)

    w_zero = 0.0 if USE_FP8_DOT else 0
    for k0 in range(0, k_dim, BK):
        if EVEN_K:
            a_t = tl.trans(
                tl.load(
                    a_base + (k0 + ok)[None, :] * sak,
                    mask=tm[:, None],
                    other=0.0,
                )
            )
        else:
            k_mask = (k0 + ok) < k_dim
            a_t = tl.trans(
                tl.load(
                    a_base + (k0 + ok)[None, :] * sak,
                    mask=tm[:, None] & k_mask[None, :],
                    other=0.0,
                )
            )
        if EVEN_N and EVEN_K:
            w = tl.load(w_base + (k0 + ok)[None, :] * swk)
        else:
            k_mask = (k0 + ok) < k_dim
            w = tl.load(
                w_base + (k0 + ok)[None, :] * swk,
                mask=nm[:, None] & k_mask[None, :],
                other=w_zero,
            )
        if USE_FP8_DOT:
            acc = tl.dot(w, a_t, acc=acc, max_num_imprecise_acc=0)
        else:
            a_f32 = a_t.to(tl.float32)
            is_hi = tl.abs(a_f32) >= 1.0
            a_hi = tl.where(is_hi, a_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            a_lo = tl.where(is_hi, 0.0, a_f32 * 18446744073709551616.0).to(tl.bfloat16)
            w_bf = (_u8_e4m3_to_bf16(w).to(tl.float32) * sa_pre[:, None]).to(
                tl.bfloat16
            )
            acc_hi = tl.dot(w_bf, a_hi, acc=acc_hi)
            acc_lo = tl.dot(w_bf, a_lo, acc=acc_lo)

    tw_f64 = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
    if APPLY_SCALE:
        tw_f64 = tw_f64 * tl.full((), routed_scale, dtype=tl.float64)
    nz_tw = tw_f64 != 0.0
    # Store FP32 weighted expert partials so portable reduction matches TMA's FP32
    # accumulation precision across cancelling experts before the final BF16 cast.
    if USE_FP8_DOT:
        a_sc = tl.load(a_sc_ptr + tok_slot, mask=tm, other=0.0)
        res_f32 = tl.trans(_scale_fp8_narrow_w2_acc(acc, sa_row, a_sc, tw_f64))
    else:
        acc_f64 = (
            acc_hi.to(tl.float64) * 18446744073709551616.0
            + acc_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_post[:, None]
        res_f32 = tl.trans(
            tl.where(nz_tw[None, :], (acc_f64 * tw_f64[None, :]).to(tl.float32), 0.0)
        )
    tl.store(
        ic3_ptr + tok_slot[:, None] * scm + on[None, :] * scn,
        res_f32,
        mask=tm[:, None] if EVEN_N else (tm[:, None] & nm[None, :]),
    )


@triton.jit
def _narrow_fp8_w13_silu_tma_kernel(
    a_ptr,
    a_sc_ptr,
    pa_desc,
    sa_row_ptr,
    ic2_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    i_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    ssae,
    ssan,
    scm,
    scn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    TOP_K: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Hopper 3D TMA + swap_ab WGMMA narrow-view Stage 1 (fused Gate+Up+SiLU)."""
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    num_pn = tl.cdiv(i_dim, BN)
    npg = GM * num_pn
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int32)
    if oe == -1:
        return

    oe64 = oe.to(tl.int64)
    n_g = (pn * BN).to(tl.int32)
    n_u = n_g + i_dim
    dn = tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    tok_idx = tok_slot // TOP_K
    a_base = a_ptr + tok_idx[:, None] * sam

    on_g = pn * BN + dn
    sa_g = tl.load(sa_row_ptr + oe64 * ssae + on_g * ssan)
    sa_u = tl.load(sa_row_ptr + oe64 * ssae + (on_g + i_dim) * ssan)
    if USE_FP8_DOT:
        acc_g = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        sa_g_pre, sa_g_post = _split_w8a16_row_scale(sa_g)
        sa_u_pre, sa_u_post = _split_w8a16_row_scale(sa_u)
        acc_g_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_g_lo = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_u_lo = tl.zeros((BN, BM), dtype=tl.float32)
    for k0 in range(0, k_dim, BK):
        a_t = tl.trans(
            tl.load(a_base + (k0 + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        wg = tl.reshape(pa_desc.load([oe, n_g, k0]), (BN, BK))
        wu = tl.reshape(pa_desc.load([oe, n_u, k0]), (BN, BK))
        if USE_FP8_DOT:
            acc_g = tl.dot(wg, a_t, acc=acc_g)
            acc_u = tl.dot(wu, a_t, acc=acc_u)
        else:
            a_f32 = a_t.to(tl.float32)
            is_hi = tl.abs(a_f32) >= 1.0
            a_hi = tl.where(is_hi, a_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            a_lo = tl.where(is_hi, 0.0, a_f32 * 18446744073709551616.0).to(tl.bfloat16)
            wg_bf = (wg.to(tl.float32) * sa_g_pre[:, None]).to(tl.bfloat16)
            wu_bf = (wu.to(tl.float32) * sa_u_pre[:, None]).to(tl.bfloat16)
            acc_g_hi = tl.dot(wg_bf, a_hi, acc=acc_g_hi)
            acc_g_lo = tl.dot(wg_bf, a_lo, acc=acc_g_lo)
            acc_u_hi = tl.dot(wu_bf, a_hi, acc=acc_u_hi)
            acc_u_lo = tl.dot(wu_bf, a_lo, acc=acc_u_lo)

    if USE_FP8_DOT:
        a_sc = tl.load(a_sc_ptr + tok_idx, mask=tm, other=0.0)
        g_f64 = _scale_fp8_narrow_acc_f64(acc_g, sa_g, a_sc)
        u_f64 = _scale_fp8_narrow_acc_f64(acc_u, sa_u, a_sc)
    else:
        g_f64 = (
            acc_g_hi.to(tl.float64) * 18446744073709551616.0
            + acc_g_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_g_post[:, None]
        u_f64 = (
            acc_u_hi.to(tl.float64) * 18446744073709551616.0
            + acc_u_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_u_post[:, None]
    act_bf16 = tl.trans(_silu_mul_f64_to_bf16(g_f64, u_f64))
    tl.store(
        ic2_ptr + tok_slot[:, None] * scm + on_g[None, :] * scn,
        act_bf16,
        mask=tm[:, None],
    )


@triton.jit
def _narrow_fp8_w2_atomic_tma_kernel(
    a_ptr,
    a_sc_ptr,
    pa_desc,
    sa_row_ptr,
    out_f32_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    ssae,
    ssan,
    stride_om,
    son,
    routed_scale,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    TOP_K: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    USE_FP8_DOT: tl.constexpr,
):
    """Hopper 3D TMA + swap_ab WGMMA narrow-view Stage 2 (direct FP32 atomic-add)."""
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    num_pn = tl.cdiv(n_dim, BN)
    npg = GM * num_pn
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int32)
    if oe == -1:
        return

    oe64 = oe.to(tl.int64)
    n0 = (pn * BN).to(tl.int32)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, BK).to(tl.int64)
    a_base = a_ptr + tok_slot[:, None] * sam
    sa_row = tl.load(sa_row_ptr + oe64 * ssae + on * ssan)
    if USE_FP8_DOT:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        sa_pre, sa_post = _split_w8a16_row_scale(sa_row)
        acc_hi = tl.zeros((BN, BM), dtype=tl.float32)
        acc_lo = tl.zeros((BN, BM), dtype=tl.float32)
    for k0 in range(0, k_dim, BK):
        a_t = tl.trans(
            tl.load(a_base + (k0 + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        w = tl.reshape(pa_desc.load([oe, n0, k0]), (BN, BK))
        if USE_FP8_DOT:
            acc = tl.dot(w, a_t, acc=acc)
        else:
            a_f32 = a_t.to(tl.float32)
            is_hi = tl.abs(a_f32) >= 1.0
            a_hi = tl.where(is_hi, a_f32 * 5.421010862427522e-20, 0.0).to(tl.bfloat16)
            a_lo = tl.where(is_hi, 0.0, a_f32 * 18446744073709551616.0).to(tl.bfloat16)
            w_bf = (w.to(tl.float32) * sa_pre[:, None]).to(tl.bfloat16)
            acc_hi = tl.dot(w_bf, a_hi, acc=acc_hi)
            acc_lo = tl.dot(w_bf, a_lo, acc=acc_lo)

    tw_f64 = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
    if APPLY_SCALE:
        tw_f64 = tw_f64 * tl.full((), routed_scale, dtype=tl.float64)
    nz_tw = tw_f64 != 0.0
    if USE_FP8_DOT:
        a_sc = tl.load(a_sc_ptr + tok_slot, mask=tm, other=0.0)
        out = tl.trans(_scale_fp8_narrow_w2_acc(acc, sa_row, a_sc, tw_f64))
    else:
        acc_f64 = (
            acc_hi.to(tl.float64) * 18446744073709551616.0
            + acc_lo.to(tl.float64) * 5.421010862427522e-20
        ) * sa_post[:, None]
        out = tl.trans(
            tl.where(nz_tw[None, :], (acc_f64 * tw_f64[None, :]).to(tl.float32), 0.0)
        )
    tok_id = tok_slot // TOP_K
    tl.atomic_add(
        out_f32_ptr + tok_id[:, None] * stride_om + on[None, :] * son,
        out,
        mask=(tm & nz_tw)[:, None],
    )


def select_narrow_moe_tile(
    *,
    num_tokens: int,
    top_k: int,
    expected_unique_experts: int | None,
    num_experts: int,
    i_dim: int,
    n2_dim: int,
    is_sm80: bool,
) -> tuple[int, int, int, int, int, int]:
    u_est = (
        max(top_k, min(num_experts, int(expected_unique_experts)))
        if expected_unique_experts is not None
        else min(num_experts, max(top_k, num_tokens * top_k // 2))
    )
    rho = (num_tokens * top_k) / float(max(1, u_est))
    stages = 2 if is_sm80 else 3
    if rho >= 44.0:
        bm, gm, warps = 64, 4, 8
        bn1 = 128 if (i_dim % 128 == 0) else (64 if i_dim % 64 == 0 else 32)
        bn2 = 128 if (n2_dim % 128 == 0) else (64 if n2_dim % 64 == 0 else 32)
    elif rho >= 24.0:
        bm, gm, warps = 32, 4, 4
        bn1 = 64 if (i_dim % 64 == 0) else 32
        bn2 = 64 if (n2_dim % 64 == 0) else 32
    else:
        bm, gm, warps = 16, 1, 4
        bn1 = 64 if (i_dim % 64 == 0) else 32
        bn2 = 64 if (n2_dim % 64 == 0) else 32
    return bm, gm, bn1, bn2, warps, stages


def _validate_packed_dual_plane(
    w_coo: DualPlane8p4TileCOO,
    name: str,
    device: torch.device,
) -> tuple[int, int, int]:
    """Validate structural shapes, dtypes, devices, and contiguity of packed weights."""
    pa = w_coo.plane_a
    if (
        pa.ndim != 3
        or pa.dtype != torch.float8_e4m3fn
        or pa.device != device
        or not pa.is_contiguous()
    ):
        raise ValueError(
            f"{name}.plane_a must be a contiguous 3D float8_e4m3fn tensor on {device}, "
            f"got shape={tuple(pa.shape)}, dtype={pa.dtype}, device={pa.device}"
        )
    num_experts, n_dim, k_dim = pa.shape
    if num_experts <= 0 or n_dim <= 0 or k_dim <= 0 or (k_dim % 2 != 0):
        raise ValueError(
            f"{name}.plane_a has invalid dimensions {tuple(pa.shape)} (expected E>0, N>0, even K>0)"
        )
    bn_tile = int(w_coo.bn_tile)
    sub_k = int(w_coo.sub_k)
    hb = int(w_coo.half_block)
    if (
        bn_tile <= 0
        or sub_k <= 0
        or hb <= 0
        or (n_dim % bn_tile != 0)
        or (k_dim % sub_k != 0)
        or (k_dim % (2 * hb) != 0)
        or (hb % sub_k != 0)
    ):
        raise ValueError(
            f"{name} tile parameters (bn_tile={bn_tile}, sub_k={sub_k}, half_block={hb}) "
            f"are incompatible with shape {tuple(pa.shape)}"
        )
    num_pn = n_dim // bn_tile
    num_pk = k_dim // sub_k
    num_row_bands = num_experts * num_pn
    num_tiles_total = num_row_bands * num_pk

    def _check_field(
        tensor: torch.Tensor,
        field: str,
        expected_shape: tuple[int, ...],
        expected_dtype: torch.dtype,
    ) -> None:
        if (
            tuple(tensor.shape) != expected_shape
            or tensor.dtype != expected_dtype
            or tensor.device != device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name}.{field} must be a contiguous {expected_dtype} tensor on {device} "
                f"with shape {expected_shape}, got shape={tuple(tensor.shape)}, "
                f"dtype={tensor.dtype}, device={tensor.device}"
            )

    _check_field(
        w_coo.plane_b, "plane_b", (num_experts, n_dim, k_dim // 2), torch.uint8
    )
    _check_field(w_coo.scale_row, "scale_row", (num_experts, n_dim), torch.float32)
    _check_field(w_coo.kshift_row, "kshift_row", (num_experts, n_dim), torch.int16)
    _check_field(
        w_coo.tile_offsets, "tile_offsets", (num_tiles_total + 1,), torch.int32
    )
    expected_exc = int(w_coo.num_exceptions)
    if expected_exc < 0 or (
        "exception_count" in w_coo.stats
        and int(w_coo.stats["exception_count"]) != expected_exc
    ):
        raise ValueError(
            f"{name}.num_exceptions ({expected_exc}) is invalid or disagrees with "
            f"stats['exception_count'] ({w_coo.stats.get('exception_count')})"
        )
    exc_shape = (expected_exc,)
    _check_field(w_coo.exc_dndk, "exc_dndk", exc_shape, torch.int32)
    _check_field(w_coo.exc_orig_i16, "exc_orig_i16", exc_shape, torch.int16)
    if w_coo.tile_kmask is not None:
        if num_pk > 64:
            raise ValueError(
                f"{name}.tile_kmask cannot represent num_pk={num_pk} > 64 K-tiles"
            )
        _check_field(w_coo.tile_kmask, "tile_kmask", (num_experts, num_pn), torch.int64)
    if (w_coo.band_offsets is None) != (w_coo.band_dngk is None):
        raise ValueError(
            f"{name}.band_offsets and {name}.band_dngk must both be set or both None"
        )
    if w_coo.band_offsets is not None and w_coo.band_dngk is not None:
        _check_field(
            w_coo.band_offsets, "band_offsets", (num_row_bands + 1,), torch.int32
        )
        _check_field(w_coo.band_dngk, "band_dngk", exc_shape, torch.int32)
    if (w_coo.tma_pa is None) != (w_coo.tma_pb is None):
        raise ValueError(
            f"{name}.tma_pa and {name}.tma_pb must both be set or both None"
        )
    if w_coo.tma_pa is not None and w_coo.tma_pb is not None:
        for desc, dname, expected_t in (
            (w_coo.tma_pa, "tma_pa", w_coo.plane_a),
            (w_coo.tma_pb, "tma_pb", w_coo.plane_b),
        ):
            base = getattr(desc, "base", None)
            if (
                base is not expected_t
                or list(getattr(desc, "shape", ())) != list(expected_t.shape)
                or list(getattr(desc, "strides", ())) != list(expected_t.stride())
                or list(getattr(desc, "block_shape", ())) != [1, bn_tile, sub_k]
            ):
                raise ValueError(
                    f"{name}.{dname} does not match {name} plane storage, shape, "
                    "strides, or block_shape"
                )
    return num_experts, n_dim, k_dim


def _validate_moe_projection_shapes(
    w1_pa: torch.Tensor,
    w2_pa: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    if w1_pa.ndim != 3 or w2_pa.ndim != 3:
        raise ValueError(
            "w1 and w2 weight planes must be 3D [num_experts, n_dim, k_dim], "
            f"got w1={tuple(w1_pa.shape)}, w2={tuple(w2_pa.shape)}"
        )
    num_experts, n1_dim, k1_dim = w1_pa.shape
    num_experts_2, n2_dim, k2_dim = w2_pa.shape
    if num_experts != num_experts_2:
        raise ValueError(
            f"w1 and w2 expert counts must match, got {num_experts} vs {num_experts_2}"
        )
    if n1_dim != 2 * k2_dim:
        raise ValueError(
            f"SwiGLU projection width mismatch: w1 N ({n1_dim}) must equal "
            f"2 * w2 K ({2 * k2_dim})"
        )
    return num_experts, n1_dim, k1_dim, n2_dim, k2_dim


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if t.numel() == 0:
        return None
    elem_bytes = t.element_size()
    base = t.untyped_storage().data_ptr()
    start = t.storage_offset() * elem_bytes
    lo = start
    hi = start
    for size, stride in zip(t.shape, t.stride()):
        if size > 1:
            delta = (size - 1) * stride * elem_bytes
            if delta >= 0:
                hi += delta
            else:
                lo += delta
    return base + lo, base + hi + elem_bytes


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device:
        return False
    sa = _tensor_byte_span(a)
    sb = _tensor_byte_span(b)
    if sa is None or sb is None:
        return False
    return sa[0] < sb[1] and sb[0] < sa[1]


def _validate_inplace_weight_non_overlap(
    out: torch.Tensor, w_coo: DualPlane8p4TileCOO, name: str
) -> None:
    """Reject in-place output aliasing any backing storage of packed weights."""
    for field in (
        "plane_a",
        "plane_b",
        "scale_row",
        "kshift_row",
        "tile_offsets",
        "exc_dndk",
        "exc_orig_i16",
        "tile_kmask",
        "band_offsets",
        "band_dngk",
    ):
        wt = getattr(w_coo, field)
        if wt is not None and _tensors_overlap(out, wt):
            raise ValueError(
                f"inplace=True output hidden_states must not alias {name}.{field}"
            )


def _validate_moe_routing_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expected_k_dim: int,
    expected_out_dim: int,
    inplace: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hidden_states.ndim != 2 or hidden_states.shape[1] != expected_k_dim:
        raise ValueError(
            f"hidden_states must have shape [num_tokens, {expected_k_dim}], "
            f"got {tuple(hidden_states.shape)}"
        )
    num_tokens = hidden_states.shape[0]
    dev = hidden_states.device
    if inplace:
        if expected_out_dim != expected_k_dim:
            raise ValueError(
                f"inplace=True requires out_dim ({expected_out_dim}) == "
                f"hidden_dim ({expected_k_dim})"
            )
        if hidden_states.stride(1) <= 0 or (
            num_tokens > 1
            and hidden_states.stride(0) < expected_out_dim * hidden_states.stride(1)
        ):
            raise ValueError(
                "inplace=True requires non-overlapping hidden_states layout with "
                f"positive inner stride, got shape={tuple(hidden_states.shape)}, "
                f"stride={hidden_states.stride()}"
            )
    if (
        topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_ids.shape[0] != num_tokens
        or topk_weights.shape != topk_ids.shape
        or topk_ids.device != dev
        or topk_weights.device != dev
    ):
        raise ValueError(
            f"topk_ids and topk_weights must be 2D tensors on {dev} with matching "
            f"shape ({num_tokens}, top_k), got topk_ids={tuple(topk_ids.shape)} "
            f"({topk_ids.device}), topk_weights={tuple(topk_weights.shape)} "
            f"({topk_weights.device})"
        )
    if inplace:
        if _tensors_overlap(hidden_states, topk_weights) or _tensors_overlap(
            hidden_states, topk_ids
        ):
            raise ValueError(
                "inplace=True output hidden_states must not alias topk_weights or topk_ids"
            )
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    return topk_weights, topk_ids


def _build_narrow_tma_descriptors(
    w1_pa: torch.Tensor,
    w2_pa: torch.Tensor,
    *,
    num_tokens: int,
    top_k: int,
    expected_unique_experts: int | None = None,
) -> tuple[Any, Any]:
    """Build on-the-fly 3D TMA descriptors for Narrow1B without retaining global refs."""
    dev = w1_pa.device
    sm80 = is_sm80_or_below(dev)
    num_experts, n1_dim, k1_dim = w1_pa.shape
    _, n2_dim, k2_dim = w2_pa.shape
    i_dim = n1_dim // 2
    _, _, bn1, bn2, _, _ = select_narrow_moe_tile(
        num_tokens=num_tokens,
        top_k=top_k,
        expected_unique_experts=expected_unique_experts,
        num_experts=num_experts,
        i_dim=i_dim,
        n2_dim=n2_dim,
        is_sm80=sm80,
    )
    bk1 = 128 if (k1_dim % 128 == 0) else (64 if k1_dim % 64 == 0 else 32)
    bk2 = 128 if (k2_dim % 128 == 0) else (64 if k2_dim % 64 == 0 else 32)
    tma_w1 = (
        _maybe_build_tma_3d(w1_pa, bn1, bk1)
        if (
            not sm80
            and bn1 >= 64
            and bk1 >= 64
            and i_dim % bn1 == 0
            and k1_dim % bk1 == 0
        )
        else None
    )
    tma_w2 = (
        _maybe_build_tma_3d(w2_pa, bn2, bk2)
        if (
            tma_w1 is not None
            and bn2 >= 64
            and bk2 >= 64
            and n2_dim % bn2 == 0
            and k2_dim % bk2 == 0
        )
        else None
    )
    return tma_w1, tma_w2


def bispec_narrow_moe_forward(
    hidden_states: torch.Tensor,
    w1_pa: torch.Tensor,
    w1_scale_row: torch.Tensor,
    w2_pa: torch.Tensor,
    w2_scale_row: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expected_unique_experts: int | None = None,
    routed_scaling_factor: float | None = None,
    use_fp8_input_quant: bool = True,
    has_dropped_slots: bool = True,
    k_active: int | None = None,
) -> torch.Tensor:
    """Execute 1-byte narrow-view MoE forward on Plane-A fast weights.

    Pass ``k_active < top_k`` only when every token uses at most the first
    ``k_active`` slots (trailing slots are pruned uniformly across all rows).

    Numerical contract (1-byte speculative filter, IEEE-754 FP32):
      Matches upstream SGLang ``fused_experts_impl`` FP32 GEMM/reduction range:
      native FP8 WGMMA (``USE_FP8_DOT=True``) and portable W8A16 (two-band
      exponent-normalized FP32 dot accumulation) accumulate dots in FP32, apply
      FP64 epilogue scaling/SwiGLU/routing factors (widening ``topk_weights``
      directly to FP64 before combining with ``routed_scaling_factor``), and
      reduce across experts via FP32 TMA atomic-add (SM90+) or FP32 weighted
      partials with FP64 reduction (portable) before casting to BF16.
    """
    num_experts, n1_dim, k1_dim, n2_dim, k2_dim = _validate_moe_projection_shapes(
        w1_pa, w2_pa
    )
    dev = hidden_states.device
    for t, tname, exp_shape, exp_dtype in (
        (w1_pa, "w1_pa", (num_experts, n1_dim, k1_dim), torch.float8_e4m3fn),
        (w2_pa, "w2_pa", (num_experts, n2_dim, k2_dim), torch.float8_e4m3fn),
        (w1_scale_row, "w1_scale_row", (num_experts, n1_dim), torch.float32),
        (w2_scale_row, "w2_scale_row", (num_experts, n2_dim), torch.float32),
    ):
        if (
            tuple(t.shape) != exp_shape
            or t.dtype != exp_dtype
            or t.device != dev
            or not t.is_contiguous()
        ):
            raise ValueError(
                f"{tname} must be a contiguous {exp_dtype} tensor on {dev} "
                f"with shape {exp_shape}, got shape={tuple(t.shape)}, "
                f"dtype={t.dtype}, device={t.device}"
            )
    topk_weights, topk_ids = _validate_moe_routing_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        expected_k_dim=k1_dim,
        expected_out_dim=n2_dim,
        inplace=False,
    )
    num_tokens = hidden_states.shape[0]
    i_dim = n1_dim // 2
    top_k = topk_ids.shape[1]
    dev = hidden_states.device
    if num_tokens == 0:
        return torch.empty((0, n2_dim), dtype=hidden_states.dtype, device=dev)

    if k_active is not None and 0 < int(k_active) < top_k:
        ka = int(k_active)
        topk_weights = topk_weights[:, :ka].contiguous()
        topk_ids = topk_ids[:, :ka].contiguous()
        top_k = ka

    sm80 = is_sm80_or_below(dev)
    bm, gm, bn1, bn2, num_warps, num_stages = select_narrow_moe_tile(
        num_tokens=num_tokens,
        top_k=top_k,
        expected_unique_experts=expected_unique_experts,
        num_experts=num_experts,
        i_dim=i_dim,
        n2_dim=n2_dim,
        is_sm80=sm80,
    )
    use_fp8_dot = bool(use_fp8_input_quant and supports_native_fp8_dot(dev))
    bk1 = 128 if (k1_dim % 128 == 0) else (64 if k1_dim % 64 == 0 else 32)
    bk2 = 128 if (k2_dim % 128 == 0) else (64 if k2_dim % 64 == 0 else 32)

    sorted_ids, expert_ids, num_tokens_post_pad = _align_moe_blocks(
        topk_ids, bm, num_experts
    )
    em_padded = sorted_ids.shape[0]
    num_valid = topk_ids.numel()

    # Hopper/Blackwell SM90+ 2-kernel TMA + swap_ab WGMMA + direct FP32 atomic-add path.
    # Build lightweight descriptors on the fly so no global cache retains weight storage.
    tma_w1, tma_w2 = _build_narrow_tma_descriptors(
        w1_pa,
        w2_pa,
        num_tokens=num_tokens,
        top_k=top_k,
        expected_unique_experts=expected_unique_experts,
    )

    # Stream-ordered per-call allocations prevent cross-call output aliasing and multi-stream races.
    ic2 = torch.empty((num_tokens * top_k, i_dim), dtype=torch.bfloat16, device=dev)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)

    if use_fp8_dot:
        a1_q = torch.empty((num_tokens, k1_dim), dtype=torch.float8_e4m3fn, device=dev)
        a1_sc = torch.empty((num_tokens, 1), dtype=torch.float32, device=dev)
        _quant_per_token_fp8(hidden_states, a1_q, a1_sc)
        a1_in, a1_s = a1_q, a1_sc.view(-1)
    else:
        a1_in, a1_s = hidden_states, w1_scale_row

    if tma_w1 is not None and tma_w2 is not None:
        _narrow_fp8_w13_silu_tma_kernel[(triton.cdiv(em_padded, bm) * (i_dim // bn1),)](
            a1_in,
            a1_s,
            tma_w1,
            w1_scale_row,
            ic2,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            i_dim,
            k1_dim,
            em_padded,
            num_valid,
            a1_in.stride(0),
            a1_in.stride(1),
            w1_scale_row.stride(0),
            w1_scale_row.stride(1),
            ic2.stride(0),
            ic2.stride(1),
            BM=bm,
            BN=bn1,
            BK=bk1,
            GM=gm,
            TOP_K=top_k,
            USE_FP8_DOT=use_fp8_dot,
            num_warps=num_warps,
            num_stages=num_stages,
        )

        if use_fp8_dot:
            a2_q = torch.empty(
                (num_tokens * top_k, i_dim), dtype=torch.float8_e4m3fn, device=dev
            )
            a2_sc = torch.empty(
                (num_tokens * top_k, 1), dtype=torch.float32, device=dev
            )
            _quant_per_token_fp8(ic2, a2_q, a2_sc)
            a2_in, a2_s = a2_q, a2_sc.view(-1)
        else:
            a2_in, a2_s = ic2, w2_scale_row

        out_f32 = torch.zeros((num_tokens, n2_dim), dtype=torch.float32, device=dev)
        ns2 = min(num_stages, 3)
        _narrow_fp8_w2_atomic_tma_kernel[
            (triton.cdiv(em_padded, bm) * (n2_dim // bn2),)
        ](
            a2_in,
            a2_s,
            tma_w2,
            w2_scale_row,
            out_f32,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            n2_dim,
            k2_dim,
            em_padded,
            num_valid,
            a2_in.stride(0),
            a2_in.stride(1),
            w2_scale_row.stride(0),
            w2_scale_row.stride(1),
            out_f32.stride(0),
            out_f32.stride(1),
            scale,
            BM=bm,
            BN=bn2,
            BK=bk2,
            GM=gm,
            TOP_K=top_k,
            APPLY_SCALE=(scale != 1.0),
            USE_FP8_DOT=use_fp8_dot,
            num_warps=num_warps,
            num_stages=ns2,
        )
        return out_f32.to(torch.bfloat16)

    # Portable <SM90 or unaligned-shape fallback (FP32 weighted partials match TMA precision).
    ic3 = torch.empty((num_tokens * top_k, n2_dim), dtype=torch.float32, device=dev)
    out_bf = torch.empty((num_tokens, n2_dim), dtype=torch.bfloat16, device=dev)
    if use_fp8_dot:
        w1_in, w2_in = w1_pa, w2_pa
    else:
        w1_in, w2_in = w1_pa.view(torch.uint8), w2_pa.view(torch.uint8)
    port_stages = min(num_stages, 3)
    _narrow_fp8_w13_silu_kernel[
        (triton.cdiv(em_padded, bm) * triton.cdiv(i_dim, bn1),)
    ](
        a1_in,
        a1_s,
        w1_in,
        w1_scale_row,
        ic2,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        i_dim,
        k1_dim,
        em_padded,
        num_valid,
        a1_in.stride(0),
        a1_in.stride(1),
        w1_pa.stride(0),
        w1_pa.stride(1),
        w1_pa.stride(2),
        w1_scale_row.stride(0),
        w1_scale_row.stride(1),
        ic2.stride(0),
        ic2.stride(1),
        BM=bm,
        BN=bn1,
        BK=bk1,
        GM=gm,
        TOP_K=top_k,
        USE_FP8_DOT=use_fp8_dot,
        EVEN_N=(i_dim % bn1 == 0),
        EVEN_K=(k1_dim % bk1 == 0),
        num_warps=num_warps,
        num_stages=port_stages,
    )

    if use_fp8_dot:
        a2_q = torch.empty(
            (num_tokens * top_k, i_dim), dtype=torch.float8_e4m3fn, device=dev
        )
        a2_sc = torch.empty((num_tokens * top_k, 1), dtype=torch.float32, device=dev)
        _quant_per_token_fp8(ic2, a2_q, a2_sc)
        a2_in, a2_s = a2_q, a2_sc.view(-1)
    else:
        a2_in, a2_s = ic2, w2_scale_row

    _narrow_fp8_w2_kernel[(triton.cdiv(em_padded, bm) * triton.cdiv(n2_dim, bn2),)](
        a2_in,
        a2_s,
        w2_in,
        w2_scale_row,
        ic3,
        topk_weights,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n2_dim,
        k2_dim,
        em_padded,
        num_valid,
        a2_in.stride(0),
        a2_in.stride(1),
        w2_pa.stride(0),
        w2_pa.stride(1),
        w2_pa.stride(2),
        w2_scale_row.stride(0),
        w2_scale_row.stride(1),
        ic3.stride(0),
        ic3.stride(1),
        scale,
        BM=bm,
        BN=bn2,
        BK=bk2,
        GM=gm,
        APPLY_SCALE=(scale != 1.0),
        USE_FP8_DOT=use_fp8_dot,
        EVEN_N=(n2_dim % bn2 == 0),
        EVEN_K=(k2_dim % bk2 == 0),
        ZERO_INACTIVE=True,
        num_warps=num_warps,
        num_stages=port_stages,
    )
    return _reduce_expert_partials(ic3.view(num_tokens, top_k, n2_dim), out_bf)


@triton.jit
def _decode_8p4_base_i16(
    pa_raw,
    nib_i32,
    ks_n,
    PA_IS_U8: tl.constexpr,
    HAS_SUBFLOOR: tl.constexpr,
    SUBFLOOR_U15: tl.constexpr,
):
    pa_i16 = (
        _u8_e4m3_to_bf16_i16(pa_raw)
        if PA_IS_U8
        else pa_raw.to(tl.bfloat16).to(tl.int16, bitcast=True)
    )
    u_pa = pa_i16.to(tl.int32) & 0xFFFF
    sign = u_pa & 0x8000
    mag = u_pa & 0x7FFF
    cand = mag + nib_i32 + ks_n[:, None]
    valid = (mag != 0) & (cand >= 0x0080) & (cand < 0x7F80)
    w_i16 = tl.where(valid, sign | cand, sign)
    if HAS_SUBFLOOR:
        w_i16 = tl.where((mag == 0) & (nib_i32 == 1), sign | SUBFLOOR_U15, w_i16)
    return w_i16


@triton.jit
def _apply_tile_coo_predot(
    w_code,
    toff_ptr,
    dndk_ptr,
    orig_i16_ptr,
    tile_idx,
    dn_local,
    ok,
    has_exc,
    IS_I16: tl.constexpr,
):
    if has_exc:
        eb = tl.load(toff_ptr + tile_idx)
        ee = tl.load(toff_ptr + tile_idx + 1)
        for idx in range(eb, ee):
            dd = tl.load(dndk_ptr + idx)
            match = (dn_local[:, None] == (dd >> 16)) & (ok[None, :] == (dd & 0xFFFF))
            if IS_I16:
                orig_val = tl.load(orig_i16_ptr + idx)
            else:
                orig_val = tl.load(orig_i16_ptr + idx).to(tl.int32) & 0xFFFF
            w_code = tl.where(match, orig_val, w_code)
    return w_code


@triton.jit
def _full_8p4_predot_kernel(
    a_ptr,
    pa_ptr,
    pb_ptr,
    ks_row_ptr,
    kmask_ptr,
    toff_ptr,
    dndk_ptr,
    orig_i16_ptr,
    c_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    spae,
    span,
    spak,
    spbe,
    spbn,
    spbk,
    skse,
    sksn,
    scm,
    scn,
    routed_scale,
    NUM_PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    GM: tl.constexpr,
    MUL_W: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    TOP_K: tl.constexpr,
    HB: tl.constexpr,
    PA_IS_U8: tl.constexpr,
    USE_KMASK: tl.constexpr,
    HAS_SUBFLOOR: tl.constexpr,
    SUBFLOOR_U15: tl.constexpr,
    ZERO_INACTIVE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    npg = GM * NUM_PN
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int64)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    if oe == -1:
        if ZERO_INACTIVE:
            z = tl.zeros((BM, BN), dtype=tl.float32 if MUL_W else tl.bfloat16)
            tl.store(
                c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
                z,
                mask=tm[:, None],
            )
        return

    ok = tl.arange(0, SUB_K).to(tl.int64)
    a_row_ptrs = a_ptr + (tok_slot // TOP_K) * sam
    a_base = a_row_ptrs[:, None]
    pa_base = pa_ptr + oe * spae + on[:, None] * span
    pb_base = pb_ptr + oe * spbe + on[:, None] * spbn

    dn_local = tl.arange(0, BN)
    row_band = oe * NUM_PN + pn
    num_pk = k_dim // SUB_K
    band_tile_base = row_band * num_pk
    band_kmask = (
        tl.load(kmask_ptr + row_band) if USE_KMASK else tl.full((), -1, dtype=tl.int64)
    )
    band_has_exc = (
        True
        if USE_KMASK
        else (
            tl.load(toff_ptr + band_tile_base)
            < tl.load(toff_ptr + band_tile_base + num_pk)
        )
    )

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    ks_n = tl.load(ks_row_ptr + oe * skse + on * sksn).to(tl.int32)
    if HB == SUB_K:
        n_iters = k_dim // (2 * SUB_K)
        for sub_i in range(0, n_iters):
            pb_off = sub_i * SUB_K
            k_lo = sub_i * (2 * SUB_K)
            k_hi = k_lo + SUB_K
            pk0 = 2 * sub_i
            pk1 = pk0 + 1
            pb_raw = tl.load(pb_base + (pb_off + ok)[None, :] * spbk).to(tl.int16)
            nib_lo = ((pb_raw << 12) >> 12).to(tl.int32)
            nib_hi = ((pb_raw << 8) >> 12).to(tl.int32)

            a0 = tl.load(
                a_base + (k_lo + ok)[None, :] * sak, mask=tm[:, None], other=0.0
            )
            pa0_raw = tl.load(pa_base + (k_lo + ok)[None, :] * spak)
            w0_i32 = _decode_8p4_base_i16(
                pa0_raw,
                nib_lo,
                ks_n,
                PA_IS_U8=PA_IS_U8,
                HAS_SUBFLOOR=HAS_SUBFLOOR,
                SUBFLOOR_U15=SUBFLOOR_U15,
            )
            has_exc0 = (
                (((band_kmask >> pk0.to(tl.int64)) & 1) != 0)
                if USE_KMASK
                else band_has_exc
            )
            w0_i32 = _apply_tile_coo_predot(
                w0_i32,
                toff_ptr,
                dndk_ptr,
                orig_i16_ptr,
                band_tile_base + pk0,
                dn_local,
                ok,
                has_exc0,
                IS_I16=False,
            )
            acc = tl.dot(
                a0,
                tl.trans(w0_i32.to(tl.int16).to(tl.bfloat16, bitcast=True)),
                acc=acc,
            )

            a1 = tl.load(
                a_base + (k_hi + ok)[None, :] * sak, mask=tm[:, None], other=0.0
            )
            pa1_raw = tl.load(pa_base + (k_hi + ok)[None, :] * spak)
            w1_i32 = _decode_8p4_base_i16(
                pa1_raw,
                nib_hi,
                ks_n,
                PA_IS_U8=PA_IS_U8,
                HAS_SUBFLOOR=HAS_SUBFLOOR,
                SUBFLOOR_U15=SUBFLOOR_U15,
            )
            has_exc1 = (
                (((band_kmask >> pk1.to(tl.int64)) & 1) != 0)
                if USE_KMASK
                else band_has_exc
            )
            w1_i32 = _apply_tile_coo_predot(
                w1_i32,
                toff_ptr,
                dndk_ptr,
                orig_i16_ptr,
                band_tile_base + pk1,
                dn_local,
                ok,
                has_exc1,
                IS_I16=False,
            )
            acc = tl.dot(
                a1,
                tl.trans(w1_i32.to(tl.int16).to(tl.bfloat16, bitcast=True)),
                acc=acc,
            )
    else:
        for pk in range(0, num_pk):
            k_off = pk * SUB_K
            blk_i = k_off // (2 * HB)
            in_blk = k_off % (2 * HB)
            pb_off = blk_i * HB + (in_blk % HB)
            pb_raw = tl.load(pb_base + (pb_off + ok)[None, :] * spbk).to(tl.int16)
            nib = tl.where(
                in_blk >= HB,
                ((pb_raw << 8) >> 12).to(tl.int32),
                ((pb_raw << 12) >> 12).to(tl.int32),
            )
            a_tile = tl.load(
                a_base + (k_off + ok)[None, :] * sak, mask=tm[:, None], other=0.0
            )
            pa_raw = tl.load(pa_base + (k_off + ok)[None, :] * spak)
            w_i32 = _decode_8p4_base_i16(
                pa_raw,
                nib,
                ks_n,
                PA_IS_U8=PA_IS_U8,
                HAS_SUBFLOOR=HAS_SUBFLOOR,
                SUBFLOOR_U15=SUBFLOOR_U15,
            )
            has_exc = (
                (((band_kmask >> pk.to(tl.int64)) & 1) != 0)
                if USE_KMASK
                else band_has_exc
            )
            w_i32 = _apply_tile_coo_predot(
                w_i32,
                toff_ptr,
                dndk_ptr,
                orig_i16_ptr,
                band_tile_base + pk,
                dn_local,
                ok,
                has_exc,
                IS_I16=False,
            )
            acc = tl.dot(
                a_tile,
                tl.trans(w_i32.to(tl.int16).to(tl.bfloat16, bitcast=True)),
                acc=acc,
            )

    if MUL_W:
        tw_val = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
        out_t = _apply_w2_routing_f64(acc, tw_val[:, None], routed_scale, APPLY_SCALE)
    else:
        out_t = acc.to(tl.bfloat16)
    tl.store(
        c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
        out_t,
        mask=tm[:, None],
    )


def select_full_moe_tile(
    *,
    num_tokens: int,
    top_k: int,
    expected_unique_experts: int | None,
    num_experts: int,
    w_coo: DualPlane8p4TileCOO,
    is_sm80: bool,
) -> tuple[int, int, int, int, int, int]:
    if expected_unique_experts is not None:
        u_est = max(top_k, min(num_experts, int(expected_unique_experts)))
    elif num_experts <= 1 or top_k >= num_experts:
        u_est = max(1, num_experts)
    else:
        p = min(1.0, max(1e-4, float(top_k) / float(num_experts)))
        u_cc = int(round(num_experts * (1.0 - (1.0 - p) ** float(max(1, num_tokens)))))
        u_est = max(top_k, min(num_experts, u_cc))
    rho = (num_tokens * top_k) / float(max(1, u_est))
    bn = w_coo.bn_tile
    sub_k = w_coo.sub_k
    if rho >= 36.0:
        bm = 64
        gm = 8
        warps = 8 if is_sm80 else 4
        stages = 1 if (is_sm80 and sub_k == 128) else 2
    elif rho >= 14.0:
        bm = 32
        gm = 4
        warps = 4
        stages = 2 if is_sm80 else 3
    else:
        bm = 16
        gm = 1
        warps = 4
        stages = 2 if is_sm80 else 3
    return sub_k, bm, bn, gm, warps, stages


def resolve_full_gemm_use_kmask(w_coo: DualPlane8p4TileCOO, coo_mode: int) -> bool:
    """Return True when the 64-bit K-tile bitmask exception-skip specialization runs."""
    if coo_mode not in (1, 2):
        raise ValueError(f"coo_mode must be 1 or 2, got {coo_mode}")
    return bool(coo_mode == 2 and w_coo.tile_kmask is not None)


def _launch_full_8p4_gemm(
    a: torch.Tensor,
    w_coo: DualPlane8p4TileCOO,
    out_c: torch.Tensor,
    tw: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    *,
    n_dim: int,
    k_dim: int,
    em_padded: int,
    num_valid: int,
    sub_k: int,
    bm: int,
    bn: int,
    gm: int,
    num_warps: int,
    num_stages: int,
    mul_w: bool,
    top_k: int,
    coo_mode: int,
    use_u8_ptr: bool,
    zero_inactive: bool = False,
    routed_scaling_factor: float | None = None,
) -> None:
    has_subfloor = w_coo.subfloor_u15 > 0
    eff_u8_ptr = bool(use_u8_ptr or has_subfloor)
    pa_in = w_coo.plane_a.view(torch.uint8) if eff_u8_ptr else w_coo.plane_a
    use_kmask = resolve_full_gemm_use_kmask(w_coo, coo_mode)
    kmask_arg = w_coo.tile_kmask if use_kmask else w_coo.tile_offsets
    predot_stages = min(num_stages, 3)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)

    _full_8p4_predot_kernel[(triton.cdiv(em_padded, bm) * (n_dim // bn),)](
        a,
        pa_in,
        w_coo.plane_b,
        w_coo.kshift_row,
        kmask_arg,
        w_coo.tile_offsets,
        w_coo.exc_dndk,
        w_coo.exc_orig_i16,
        out_c,
        tw,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n_dim,
        k_dim,
        em_padded,
        num_valid,
        a.stride(0),
        a.stride(1),
        w_coo.plane_a.stride(0),
        w_coo.plane_a.stride(1),
        w_coo.plane_a.stride(2),
        w_coo.plane_b.stride(0),
        w_coo.plane_b.stride(1),
        w_coo.plane_b.stride(2),
        w_coo.kshift_row.stride(0),
        w_coo.kshift_row.stride(1),
        out_c.stride(1),
        out_c.stride(2),
        scale,
        NUM_PN=n_dim // bn,
        BM=bm,
        BN=bn,
        SUB_K=sub_k,
        GM=gm,
        MUL_W=mul_w,
        APPLY_SCALE=(mul_w and (scale != 1.0)),
        TOP_K=top_k,
        HB=w_coo.half_block,
        PA_IS_U8=eff_u8_ptr,
        USE_KMASK=use_kmask,
        HAS_SUBFLOOR=has_subfloor,
        SUBFLOOR_U15=int(w_coo.subfloor_u15),
        ZERO_INACTIVE=zero_inactive,
        num_warps=num_warps,
        num_stages=predot_stages,
    )


@triton.jit
def _decode_dense_predot_bf16_tile(pa_bf16, nib_i16, ks_i16):
    pa_i16 = pa_bf16.to(tl.int16, bitcast=True)
    w_i16 = tl.where(
        (pa_i16 & 0x7FFF) != 0,
        pa_i16 + nib_i16 + ks_i16[:, None],
        pa_i16,
    )
    return w_i16.to(tl.bfloat16, bitcast=True)


@triton.jit
def _fast_band_8p4_gemm_kernel(
    a_ptr,
    pa_ptr,
    pb_ptr,
    sa_row_ptr,
    band_off_ptr,
    band_dngk_ptr,
    band_orig_ptr,
    c_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    bad_cnt_ptr,
    bad_list_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    spae,
    span,
    spak,
    spbe,
    spbn,
    spbk,
    ssae,
    ssan,
    scm,
    scn,
    routed_scale,
    NUM_PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    GM: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_W: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    ZERO_INACTIVE: tl.constexpr,
    BLK_E: tl.constexpr,
    MAX_BAD: tl.constexpr,
):
    """Pointer fast-band 8+4 kernel: 1-op post-dot decode + Band-COO + IEEE-754 repair guard."""
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    npg = GM * NUM_PN
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int64)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    if oe == -1:
        if ZERO_INACTIVE:
            z = tl.zeros((BM, BN), dtype=tl.float32 if MUL_W else tl.bfloat16)
            tl.store(
                c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
                z,
                mask=tm[:, None],
            )
        return

    ok = tl.arange(0, SUB_K).to(tl.int64)
    tok_idx = tok_slot // TOP_K if TOP_K > 1 else tok_slot
    a_base = (a_ptr + tok_idx * sam)[:, None]
    pa_base = pa_ptr + oe * spae + on[:, None] * span
    pb_base = pb_ptr + oe * spbe + on[:, None] * spbn

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for sub_i in range(0, k_dim // (2 * SUB_K)):
        pb_off = sub_i * SUB_K
        k_lo = sub_i * (2 * SUB_K)
        k_hi = k_lo + SUB_K
        pb_u8 = tl.load(pb_base + (pb_off + ok)[None, :] * spbk)

        a0_t = tl.trans(
            tl.load(a_base + (k_lo + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa0_i16 = (
            tl.load(pa_base + (k_lo + ok)[None, :] * spak)
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_lo = (pb_u8.to(tl.int16) << 12) >> 12
        acc = tl.dot((pa0_i16 + nib_lo).to(tl.bfloat16, bitcast=True), a0_t, acc=acc)

        a1_t = tl.trans(
            tl.load(a_base + (k_hi + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa1_i16 = (
            tl.load(pa_base + (k_hi + ok)[None, :] * spak)
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_hi = (pb_u8.to(tl.int16) << 8) >> 12
        acc = tl.dot((pa1_i16 + nib_hi).to(tl.bfloat16, bitcast=True), a1_t, acc=acc)

    sa_n = tl.load(sa_row_ptr + oe * ssae + on * ssan)
    pre_bad = ((acc - acc) != 0.0) | ((sa_n[:, None] > 1.0) & (tl.abs(acc) < 1e-34))
    acc = acc * sa_n[:, None]
    pre_bad = pre_bad | ((acc - acc) != 0.0)

    row_band = oe * NUM_PN + pn
    tb = tl.load(band_off_ptr + row_band)
    te = tl.load(band_off_ptr + row_band + 1)
    if tb < te:
        dn_local = tl.arange(0, BN)
        e_offs = tl.arange(0, BLK_E)
        dc = tl.zeros((BN, BM), dtype=tl.float32)
        for base_e in range(tb, te, BLK_E):
            idx = base_e + e_offs
            em_v = idx < te
            dd = tl.load(band_dngk_ptr + idx, mask=em_v, other=0)
            dn_v = tl.where(em_v, dd >> 16, -1)
            gk_v = (dd & 0xFFFF).to(tl.int64)
            ov_v = tl.load(band_orig_ptr + idx, mask=em_v, other=0).to(
                tl.bfloat16, bitcast=True
            )
            a_mat = tl.trans(
                tl.load(
                    a_base + gk_v[None, :] * sak,
                    mask=tm[:, None] & em_v[None, :],
                    other=0.0,
                )
            )
            w_mat = tl.where(dn_local[:, None] == dn_v[None, :], ov_v[None, :], 0.0).to(
                tl.bfloat16
            )
            dc = tl.dot(w_mat, a_mat, acc=dc)
        total = acc + dc
        bad = pre_bad | (
            (dc != 0.0)
            & (
                ((total - total) != 0.0)
                | ((tl.abs(acc) + tl.abs(dc)) > 4096.0 * tl.abs(total))
            )
        )
        if tl.max(bad.to(tl.int32)) != 0:
            slot = tl.atomic_add(bad_cnt_ptr, 1)
            if slot < MAX_BAD:
                tl.store(bad_list_ptr + slot, (pm << 32) | pn)
        acc = total
    else:
        if tl.max(pre_bad.to(tl.int32)) != 0:
            slot = tl.atomic_add(bad_cnt_ptr, 1)
            if slot < MAX_BAD:
                tl.store(bad_list_ptr + slot, (pm << 32) | pn)

    if MUL_W:
        tw_val = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
        out_t = tl.trans(
            _apply_w2_routing_f64(acc, tw_val[None, :], routed_scale, APPLY_SCALE)
        )
    else:
        out_t = tl.trans(acc).to(tl.bfloat16)
    tl.store(
        c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
        out_t,
        mask=tm[:, None],
    )


@triton.jit
def _fast_band_8p4_gemm_tma_kernel(
    a_ptr,
    pa_desc,
    pb_desc,
    sa_row_ptr,
    band_off_ptr,
    band_dngk_ptr,
    band_orig_ptr,
    c_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    bad_cnt_ptr,
    bad_list_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    ssae,
    ssan,
    scm,
    scn,
    routed_scale,
    NUM_PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    GM: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_W: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    ZERO_INACTIVE: tl.constexpr,
    BLK_E: tl.constexpr,
    MAX_BAD: tl.constexpr,
):
    """Hopper 3D TMA + swap_ab WGMMA 8+4 kernel: 1-op post-dot decode + Band-COO + guard."""
    pid = tl.program_id(0).to(tl.int64)
    num_pm = tl.cdiv(em_padded, BM)
    npg = GM * NUM_PN
    gid = pid // npg
    fm = gid * GM
    gsm = min(num_pm - fm, GM)
    pm = fm + ((pid % npg) % gsm)
    pn = (pid % npg) // gsm

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int32)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    if oe == -1:
        if ZERO_INACTIVE:
            z = tl.zeros((BM, BN), dtype=tl.float32 if MUL_W else tl.bfloat16)
            tl.store(
                c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
                z,
                mask=tm[:, None],
            )
        return

    oe64 = oe.to(tl.int64)
    n0 = (pn * BN).to(tl.int32)
    ok = tl.arange(0, SUB_K).to(tl.int64)
    tok_idx = tok_slot // TOP_K if TOP_K > 1 else tok_slot
    a_base = (a_ptr + tok_idx * sam)[:, None]

    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for sub_i in range(0, k_dim // (2 * SUB_K)):
        pb_off = sub_i * SUB_K
        k_lo = sub_i * (2 * SUB_K)
        k_hi = k_lo + SUB_K
        pb_u8 = tl.reshape(pb_desc.load([oe, n0, pb_off]), (BN, SUB_K))

        a0_t = tl.trans(
            tl.load(a_base + (k_lo + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa0_i16 = (
            tl.reshape(pa_desc.load([oe, n0, k_lo]), (BN, SUB_K))
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_lo = (pb_u8.to(tl.int16) << 12) >> 12
        acc = tl.dot((pa0_i16 + nib_lo).to(tl.bfloat16, bitcast=True), a0_t, acc=acc)

        a1_t = tl.trans(
            tl.load(a_base + (k_hi + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa1_i16 = (
            tl.reshape(pa_desc.load([oe, n0, k_hi]), (BN, SUB_K))
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_hi = (pb_u8.to(tl.int16) << 8) >> 12
        acc = tl.dot((pa1_i16 + nib_hi).to(tl.bfloat16, bitcast=True), a1_t, acc=acc)

    sa_n = tl.load(sa_row_ptr + oe64 * ssae + on * ssan)
    pre_bad = ((acc - acc) != 0.0) | ((sa_n[:, None] > 1.0) & (tl.abs(acc) < 1e-34))
    acc = acc * sa_n[:, None]
    pre_bad = pre_bad | ((acc - acc) != 0.0)

    row_band = oe64 * NUM_PN + pn
    tb = tl.load(band_off_ptr + row_band)
    te = tl.load(band_off_ptr + row_band + 1)
    if tb < te:
        dn_local = tl.arange(0, BN)
        e_offs = tl.arange(0, BLK_E)
        dc = tl.zeros((BN, BM), dtype=tl.float32)
        for base_e in range(tb, te, BLK_E):
            idx = base_e + e_offs
            em_v = idx < te
            dd = tl.load(band_dngk_ptr + idx, mask=em_v, other=0)
            dn_v = tl.where(em_v, dd >> 16, -1)
            gk_v = (dd & 0xFFFF).to(tl.int64)
            ov_v = tl.load(band_orig_ptr + idx, mask=em_v, other=0).to(
                tl.bfloat16, bitcast=True
            )
            a_mat = tl.trans(
                tl.load(
                    a_base + gk_v[None, :] * sak,
                    mask=tm[:, None] & em_v[None, :],
                    other=0.0,
                )
            )
            w_mat = tl.where(dn_local[:, None] == dn_v[None, :], ov_v[None, :], 0.0).to(
                tl.bfloat16
            )
            dc = tl.dot(w_mat, a_mat, acc=dc)
        total = acc + dc
        bad = pre_bad | (
            (dc != 0.0)
            & (
                ((total - total) != 0.0)
                | ((tl.abs(acc) + tl.abs(dc)) > 4096.0 * tl.abs(total))
            )
        )
        if tl.max(bad.to(tl.int32)) != 0:
            slot = tl.atomic_add(bad_cnt_ptr, 1)
            if slot < MAX_BAD:
                tl.store(bad_list_ptr + slot, (pm << 32) | pn)
        acc = total
    else:
        if tl.max(pre_bad.to(tl.int32)) != 0:
            slot = tl.atomic_add(bad_cnt_ptr, 1)
            if slot < MAX_BAD:
                tl.store(bad_list_ptr + slot, (pm << 32) | pn)

    if MUL_W:
        tw_val = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
        out_t = tl.trans(
            _apply_w2_routing_f64(acc, tw_val[None, :], routed_scale, APPLY_SCALE)
        )
    else:
        out_t = tl.trans(acc).to(tl.bfloat16)
    tl.store(
        c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
        out_t,
        mask=tm[:, None],
    )


@triton.jit
def _repair_bad_band_8p4_kernel(
    a_ptr,
    pa_ptr,
    pb_ptr,
    ks_row_ptr,
    band_dngk_ptr,
    toff_ptr,
    dndk_ptr,
    orig_i16_ptr,
    c_ptr,
    tw_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    bad_cnt_ptr,
    bad_list_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    spae,
    span,
    spak,
    spbe,
    spbn,
    spbk,
    skse,
    sksn,
    scm,
    scn,
    routed_scale,
    NUM_PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    TOP_K: tl.constexpr,
    MUL_W: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    BLK_E: tl.constexpr,
    MAX_BAD: tl.constexpr,
    PREDOT_ON_REVAL: tl.constexpr,
):
    """Single-CTA exact pre-dot / two-part SUB_K repair for condition-flagged tiles."""
    n_bad = tl.load(bad_cnt_ptr)
    if n_bad == 0:
        return
    overflow = n_bad > MAX_BAD
    total_work = (
        tl.cdiv(tl.load(ntp_ptr), BM).to(tl.int64) * NUM_PN
        if overflow
        else n_bad.to(tl.int64)
    )
    ok = tl.arange(0, SUB_K).to(tl.int64)
    dn_local = tl.arange(0, BN)
    e_offs = tl.arange(0, BLK_E)
    num_pk = k_dim // SUB_K

    for work_i in range(0, total_work):
        if overflow:
            pm = work_i // NUM_PN
            pn = work_i % NUM_PN
        else:
            packed_id = tl.load(bad_list_ptr + work_i)
            pm = packed_id >> 32
            pn = packed_id & 0xFFFFFFFF

        oe = tl.load(ei_ptr + pm).to(tl.int64)
        if oe != -1:
            ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
            tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
            tm = tok_slot < num_valid
            on = pn * BN + tl.arange(0, BN).to(tl.int64)
            tok_idx = tok_slot // TOP_K if TOP_K > 1 else tok_slot
            a_base = (a_ptr + tok_idx * sam)[:, None]
            pa_base = pa_ptr + oe * spae + on[:, None] * span
            pb_base = pb_ptr + oe * spbe + on[:, None] * spbn
            ks_n = tl.load(ks_row_ptr + oe * skse + on * sksn).to(tl.int16)
            band_tile_base = (oe * NUM_PN + pn) * num_pk

            acc = tl.zeros((BN, BM), dtype=tl.float32)
            for sub_i in range(0, k_dim // (2 * SUB_K)):
                pb_off = sub_i * SUB_K
                k_lo = sub_i * (2 * SUB_K)
                k_hi = k_lo + SUB_K
                pk0 = 2 * sub_i
                pk1 = pk0 + 1
                pb_raw = tl.load(pb_base + (pb_off + ok)[None, :] * spbk).to(tl.int16)
                nib_lo = (pb_raw << 12) >> 12
                nib_hi = (pb_raw << 8) >> 12

                a0_t = tl.trans(
                    tl.load(
                        a_base + (k_lo + ok)[None, :] * sak, mask=tm[:, None], other=0.0
                    )
                )
                pa0 = tl.load(pa_base + (k_lo + ok)[None, :] * spak).to(tl.bfloat16)
                w0_bf = _decode_dense_predot_bf16_tile(pa0, nib_lo, ks_n)
                eb0 = tl.load(toff_ptr + band_tile_base + pk0)
                ee0 = tl.load(toff_ptr + band_tile_base + pk0 + 1)
                if PREDOT_ON_REVAL:
                    if eb0 < ee0:
                        w0_i16 = w0_bf.to(tl.int16, bitcast=True)
                        for idx in range(eb0, ee0):
                            dd_t = tl.load(dndk_ptr + idx)
                            m_t = (dn_local[:, None] == (dd_t >> 16)) & (
                                ok[None, :] == (dd_t & 0xFFFF)
                            )
                            w0_i16 = tl.where(m_t, tl.load(orig_i16_ptr + idx), w0_i16)
                        w0_bf = w0_i16.to(tl.bfloat16, bitcast=True)
                    acc = tl.dot(w0_bf, a0_t, acc=acc)
                else:
                    d0 = tl.dot(w0_bf, a0_t)
                    if eb0 < ee0:
                        c0 = tl.zeros((BN, BM), dtype=tl.float32)
                        for base_e in range(eb0, ee0, BLK_E):
                            idx = base_e + e_offs
                            em_v = idx < ee0
                            dd_t = tl.load(band_dngk_ptr + idx, mask=em_v, other=0)
                            dn_v = tl.where(em_v, dd_t >> 16, -1)
                            gk_v = (dd_t & 0xFFFF).to(tl.int64)
                            ov_v = tl.load(orig_i16_ptr + idx, mask=em_v, other=0).to(
                                tl.bfloat16, bitcast=True
                            )
                            am = tl.trans(
                                tl.load(
                                    a_base + gk_v[None, :] * sak,
                                    mask=tm[:, None] & em_v[None, :],
                                    other=0.0,
                                )
                            )
                            wm = tl.where(
                                dn_local[:, None] == dn_v[None, :], ov_v[None, :], 0.0
                            ).to(tl.bfloat16)
                            c0 = tl.dot(wm, am, acc=c0)
                        acc = acc + d0 + c0
                    else:
                        acc = acc + d0

                a1_t = tl.trans(
                    tl.load(
                        a_base + (k_hi + ok)[None, :] * sak, mask=tm[:, None], other=0.0
                    )
                )
                pa1 = tl.load(pa_base + (k_hi + ok)[None, :] * spak).to(tl.bfloat16)
                w1_bf = _decode_dense_predot_bf16_tile(pa1, nib_hi, ks_n)
                eb1 = tl.load(toff_ptr + band_tile_base + pk1)
                ee1 = tl.load(toff_ptr + band_tile_base + pk1 + 1)
                if PREDOT_ON_REVAL:
                    if eb1 < ee1:
                        w1_i16 = w1_bf.to(tl.int16, bitcast=True)
                        for idx in range(eb1, ee1):
                            dd_t = tl.load(dndk_ptr + idx)
                            m_t = (dn_local[:, None] == (dd_t >> 16)) & (
                                ok[None, :] == (dd_t & 0xFFFF)
                            )
                            w1_i16 = tl.where(m_t, tl.load(orig_i16_ptr + idx), w1_i16)
                        w1_bf = w1_i16.to(tl.bfloat16, bitcast=True)
                    acc = tl.dot(w1_bf, a1_t, acc=acc)
                else:
                    d1 = tl.dot(w1_bf, a1_t)
                    if eb1 < ee1:
                        c1 = tl.zeros((BN, BM), dtype=tl.float32)
                        for base_e in range(eb1, ee1, BLK_E):
                            idx = base_e + e_offs
                            em_v = idx < ee1
                            dd_t = tl.load(band_dngk_ptr + idx, mask=em_v, other=0)
                            dn_v = tl.where(em_v, dd_t >> 16, -1)
                            gk_v = (dd_t & 0xFFFF).to(tl.int64)
                            ov_v = tl.load(orig_i16_ptr + idx, mask=em_v, other=0).to(
                                tl.bfloat16, bitcast=True
                            )
                            am = tl.trans(
                                tl.load(
                                    a_base + gk_v[None, :] * sak,
                                    mask=tm[:, None] & em_v[None, :],
                                    other=0.0,
                                )
                            )
                            wm = tl.where(
                                dn_local[:, None] == dn_v[None, :], ov_v[None, :], 0.0
                            ).to(tl.bfloat16)
                            c1 = tl.dot(wm, am, acc=c1)
                        acc = acc + d1 + c1
                    else:
                        acc = acc + d1

            if MUL_W:
                tw_val = tl.load(tw_ptr + tok_slot, mask=tm, other=0.0).to(tl.float64)
                out_t = tl.trans(
                    _apply_w2_routing_f64(
                        acc, tw_val[None, :], routed_scale, APPLY_SCALE
                    )
                )
            else:
                out_t = tl.trans(acc).to(tl.bfloat16)
            tl.store(
                c_ptr + scm * tok_slot[:, None] + scn * on[None, :],
                out_t,
                mask=tm[:, None],
            )
    tl.store(bad_cnt_ptr, 0)


def _launch_fast_band_stage(
    a: torch.Tensor,
    w_coo: DualPlane8p4TileCOO,
    out_c: torch.Tensor,
    tw: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    bad_cnt: torch.Tensor,
    bad_list: torch.Tensor,
    *,
    n_dim: int,
    k_dim: int,
    em_padded: int,
    num_valid: int,
    sub_k: int,
    bm: int,
    bn: int,
    gm: int,
    num_warps: int,
    num_stages: int,
    top_k: int,
    mul_w: bool,
    zero_inactive: bool,
    predot_on_reval: bool,
    is_hopper_cuda: bool,
    routed_scaling_factor: float | None = None,
) -> None:
    assert w_coo.band_offsets is not None and w_coo.band_dngk is not None
    blk_e = 16 if (bn < 64 or bm >= 64) else 32
    scm = out_c.stride(1) if mul_w else out_c.stride(0)
    scn = out_c.stride(2) if mul_w else out_c.stride(1)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    apply_scale = bool(mul_w and (scale != 1.0))
    grid = (triton.cdiv(em_padded, bm) * (n_dim // bn),)
    kw: dict[str, Any] = {"num_warps": num_warps, "num_stages": num_stages}
    if is_hopper_cuda and bm == 64 and w_coo.tma_pa is not None:
        kw["maxnreg"] = 128

    if w_coo.tma_pa is not None and w_coo.tma_pb is not None:
        _fast_band_8p4_gemm_tma_kernel[grid](
            a,
            w_coo.tma_pa,
            w_coo.tma_pb,
            w_coo.scale_row,
            w_coo.band_offsets,
            w_coo.band_dngk,
            w_coo.exc_orig_i16,
            out_c,
            tw,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            bad_cnt,
            bad_list,
            n_dim,
            k_dim,
            em_padded,
            num_valid,
            a.stride(0),
            a.stride(1),
            w_coo.scale_row.stride(0),
            w_coo.scale_row.stride(1),
            scm,
            scn,
            scale,
            NUM_PN=n_dim // bn,
            BM=bm,
            BN=bn,
            SUB_K=sub_k,
            GM=gm,
            TOP_K=top_k,
            MUL_W=mul_w,
            APPLY_SCALE=apply_scale,
            ZERO_INACTIVE=zero_inactive,
            BLK_E=blk_e,
            MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
            **kw,
        )
    else:
        kw["num_stages"] = min(num_stages, 3)
        _fast_band_8p4_gemm_kernel[grid](
            a,
            w_coo.plane_a,
            w_coo.plane_b,
            w_coo.scale_row,
            w_coo.band_offsets,
            w_coo.band_dngk,
            w_coo.exc_orig_i16,
            out_c,
            tw,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            bad_cnt,
            bad_list,
            n_dim,
            k_dim,
            em_padded,
            num_valid,
            a.stride(0),
            a.stride(1),
            w_coo.plane_a.stride(0),
            w_coo.plane_a.stride(1),
            w_coo.plane_a.stride(2),
            w_coo.plane_b.stride(0),
            w_coo.plane_b.stride(1),
            w_coo.plane_b.stride(2),
            w_coo.scale_row.stride(0),
            w_coo.scale_row.stride(1),
            scm,
            scn,
            scale,
            NUM_PN=n_dim // bn,
            BM=bm,
            BN=bn,
            SUB_K=sub_k,
            GM=gm,
            TOP_K=top_k,
            MUL_W=mul_w,
            APPLY_SCALE=apply_scale,
            ZERO_INACTIVE=zero_inactive,
            BLK_E=blk_e,
            MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
            **kw,
        )

    _repair_bad_band_8p4_kernel[(1,)](
        a,
        w_coo.plane_a,
        w_coo.plane_b,
        w_coo.kshift_row,
        w_coo.band_dngk,
        w_coo.tile_offsets,
        w_coo.exc_dndk,
        w_coo.exc_orig_i16,
        out_c,
        tw,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        bad_cnt,
        bad_list,
        n_dim,
        k_dim,
        em_padded,
        num_valid,
        a.stride(0),
        a.stride(1),
        w_coo.plane_a.stride(0),
        w_coo.plane_a.stride(1),
        w_coo.plane_a.stride(2),
        w_coo.plane_b.stride(0),
        w_coo.plane_b.stride(1),
        w_coo.plane_b.stride(2),
        w_coo.kshift_row.stride(0),
        w_coo.kshift_row.stride(1),
        scm,
        scn,
        scale,
        NUM_PN=n_dim // bn,
        BM=bm,
        BN=bn,
        SUB_K=sub_k,
        TOP_K=top_k,
        MUL_W=mul_w,
        APPLY_SCALE=apply_scale,
        BLK_E=blk_e,
        MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
        PREDOT_ON_REVAL=predot_on_reval,
        num_warps=4,
        num_stages=1,
    )


@triton.jit
def _exact_recompute_band_1tok(
    a_row_ptr,
    pa_ptr,
    pb_ptr,
    ks_row_ptr,
    toff_ptr,
    dndk_ptr,
    orig_i16_ptr,
    oe,
    pn,
    k_dim,
    sak,
    spae,
    span,
    spak,
    spbe,
    spbn,
    spbk,
    skse,
    sksn,
    NUM_PN: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    PREDOT: tl.constexpr,
):
    """Exact 1-token x BN-row recompute (16-elem MMA chunks for PREDOT, two-part SUB_K otherwise)."""
    dn = tl.arange(0, BN)
    on = pn * BN + dn.to(tl.int64)
    pa_base = pa_ptr + oe * spae + on[:, None] * span
    pb_base = pb_ptr + oe * spbe + on[:, None] * spbn
    ks_n = tl.load(ks_row_ptr + oe * skse + on * sksn).to(tl.int16)
    num_pk = k_dim // SUB_K
    band_tile_base = (oe * NUM_PN + pn) * num_pk
    ok16 = tl.arange(0, 16).to(tl.int64)
    acc = tl.zeros((BN,), dtype=tl.float32)

    for sub_i in tl.range(0, k_dim // (2 * SUB_K), num_stages=1):
        pb_off = sub_i * SUB_K
        k_lo = sub_i * (2 * SUB_K)
        k_hi = k_lo + SUB_K
        pk0 = 2 * sub_i
        pk1 = pk0 + 1

        eb0 = tl.load(toff_ptr + band_tile_base + pk0)
        ee0 = tl.load(toff_ptr + band_tile_base + pk0 + 1)
        if PREDOT:
            for c16 in tl.static_range(0, SUB_K, 16):
                k_c = k_lo + c16 + ok16
                xv = tl.load(a_row_ptr + k_c * sak).to(tl.float32)
                pbr = tl.load(pb_base + (pb_off + c16 + ok16)[None, :] * spbk).to(
                    tl.int16
                )
                nib = (pbr << 12) >> 12
                pa = tl.load(pa_base + k_c[None, :] * spak).to(tl.bfloat16)
                w_bf = _decode_dense_predot_bf16_tile(pa, nib, ks_n)
                if eb0 < ee0:
                    w_i16 = w_bf.to(tl.int16, bitcast=True)
                    for idx in range(eb0, ee0):
                        dd = tl.load(dndk_ptr + idx)
                        dk = dd & 0xFFFF
                        if (dk >= c16) & (dk < (c16 + 16)):
                            m = (dn[:, None] == (dd >> 16)) & (
                                ok16[None, :] == (dk - c16)
                            )
                            w_i16 = tl.where(m, tl.load(orig_i16_ptr + idx), w_i16)
                    w_bf = w_i16.to(tl.bfloat16, bitcast=True)
                acc += tl.sum(w_bf.to(tl.float32) * xv[None, :], axis=1)
        else:
            d0 = tl.zeros((BN,), dtype=tl.float32)
            for c16 in tl.static_range(0, SUB_K, 16):
                k_c = k_lo + c16 + ok16
                xv = tl.load(a_row_ptr + k_c * sak).to(tl.float32)
                pbr = tl.load(pb_base + (pb_off + c16 + ok16)[None, :] * spbk).to(
                    tl.int16
                )
                nib = (pbr << 12) >> 12
                pa = tl.load(pa_base + k_c[None, :] * spak).to(tl.bfloat16)
                w_bf = _decode_dense_predot_bf16_tile(pa, nib, ks_n)
                d0 += tl.sum(w_bf.to(tl.float32) * xv[None, :], axis=1)
            c0 = tl.zeros((BN,), dtype=tl.float32)
            if eb0 < ee0:
                for idx in range(eb0, ee0):
                    dd = tl.load(dndk_ptr + idx)
                    dn_e = dd >> 16
                    gk_e = (k_lo + (dd & 0xFFFF)).to(tl.int64)
                    ov = (
                        tl.load(orig_i16_ptr + idx)
                        .to(tl.bfloat16, bitcast=True)
                        .to(tl.float32)
                    )
                    xv_e = tl.load(a_row_ptr + gk_e * sak).to(tl.float32)
                    c0 += tl.where(dn == dn_e, ov * xv_e, 0.0)
            acc = acc + d0 + c0

        eb1 = tl.load(toff_ptr + band_tile_base + pk1)
        ee1 = tl.load(toff_ptr + band_tile_base + pk1 + 1)
        if PREDOT:
            for c16 in tl.static_range(0, SUB_K, 16):
                k_c = k_hi + c16 + ok16
                xv = tl.load(a_row_ptr + k_c * sak).to(tl.float32)
                pbr = tl.load(pb_base + (pb_off + c16 + ok16)[None, :] * spbk).to(
                    tl.int16
                )
                nib = (pbr << 8) >> 12
                pa = tl.load(pa_base + k_c[None, :] * spak).to(tl.bfloat16)
                w_bf = _decode_dense_predot_bf16_tile(pa, nib, ks_n)
                if eb1 < ee1:
                    w_i16 = w_bf.to(tl.int16, bitcast=True)
                    for idx in range(eb1, ee1):
                        dd = tl.load(dndk_ptr + idx)
                        dk = dd & 0xFFFF
                        if (dk >= c16) & (dk < (c16 + 16)):
                            m = (dn[:, None] == (dd >> 16)) & (
                                ok16[None, :] == (dk - c16)
                            )
                            w_i16 = tl.where(m, tl.load(orig_i16_ptr + idx), w_i16)
                    w_bf = w_i16.to(tl.bfloat16, bitcast=True)
                acc += tl.sum(w_bf.to(tl.float32) * xv[None, :], axis=1)
        else:
            d1 = tl.zeros((BN,), dtype=tl.float32)
            for c16 in tl.static_range(0, SUB_K, 16):
                k_c = k_hi + c16 + ok16
                xv = tl.load(a_row_ptr + k_c * sak).to(tl.float32)
                pbr = tl.load(pb_base + (pb_off + c16 + ok16)[None, :] * spbk).to(
                    tl.int16
                )
                nib = (pbr << 8) >> 12
                pa = tl.load(pa_base + k_c[None, :] * spak).to(tl.bfloat16)
                w_bf = _decode_dense_predot_bf16_tile(pa, nib, ks_n)
                d1 += tl.sum(w_bf.to(tl.float32) * xv[None, :], axis=1)
            c1 = tl.zeros((BN,), dtype=tl.float32)
            if eb1 < ee1:
                for idx in range(eb1, ee1):
                    dd = tl.load(dndk_ptr + idx)
                    dn_e = dd >> 16
                    gk_e = (k_hi + (dd & 0xFFFF)).to(tl.int64)
                    ov = (
                        tl.load(orig_i16_ptr + idx)
                        .to(tl.bfloat16, bitcast=True)
                        .to(tl.float32)
                    )
                    xv_e = tl.load(a_row_ptr + gk_e * sak).to(tl.float32)
                    c1 += tl.where(dn == dn_e, ov * xv_e, 0.0)
            acc = acc + d1 + c1
    return acc


@triton.jit
def _splitk_8p4_tma_kernel(
    a_ptr,
    pa_desc,
    pb_desc,
    sa_row_ptr,
    band_off_ptr,
    band_dngk_ptr,
    band_orig_ptr,
    part_ptr,
    abs_ptr,
    st_ptr,
    ei_ptr,
    ntp_ptr,
    n_dim,
    k_dim,
    em_padded,
    num_valid,
    sam,
    sak,
    ssae,
    ssan,
    sps,
    spm,
    spn,
    sas,
    sasm,
    sasn,
    NUM_PN: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SUB_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    BLK_E: tl.constexpr,
):
    """Wave-saturating Hopper 3D TMA Split-K 8+4 kernel for small M (M <= 8).

    Accumulates each standalone ``SUB_K`` BF16 ``tl.dot`` FP32 tile product in
    53-bit FP64 while tracking pre-cancellation ``|tile_dot * scale|`` in FP32.
    Signals non-finite values, high-scale WGMMA underflow, FP32 magnitude rescaling
    underflow (< 2^-126), and FP32 range overflow via NaN in ``part_ptr``; slice
    ``SPLIT_K`` stores exact Band-COO ``dc`` and ``abs_ptr`` stores per-split tile
    magnitudes so reducers detect both dense tile-level cancellation and Band-COO
    cancellation with zero hot-path atomics.
    """
    pid = tl.program_id(0).to(tl.int64)
    sk = pid % SPLIT_K
    tile_id = pid // SPLIT_K
    pn = tile_id % NUM_PN
    pm = tile_id // NUM_PN

    if pm * BM >= tl.load(ntp_ptr):
        return
    ot_id = pm * BM + tl.arange(0, BM).to(tl.int64)
    tok_slot = tl.load(st_ptr + ot_id).to(tl.int64)
    tm = tok_slot < num_valid
    oe = tl.load(ei_ptr + pm).to(tl.int32)
    if oe == -1:
        return

    oe64 = oe.to(tl.int64)
    n0 = (pn * BN).to(tl.int32)
    on = pn * BN + tl.arange(0, BN).to(tl.int64)
    ok = tl.arange(0, SUB_K).to(tl.int64)
    tok_idx = tok_slot // TOP_K if TOP_K > 1 else tok_slot
    a_base = (a_ptr + tok_idx * sam)[:, None]

    total_pairs = k_dim // (2 * SUB_K)
    pairs_per_split = tl.cdiv(total_pairs, SPLIT_K)
    s_beg = sk.to(tl.int32) * pairs_per_split
    s_end = tl.minimum(total_pairs, s_beg + pairs_per_split)

    # Accumulate each standalone SUB_K BF16 WGMMA FP32 tile product in 53-bit FP64
    # while summing pre-cancellation |tile_dot| in FP32 so reducers detect both
    # intra-split and cross-split cancellation exceeding 2^24.
    acc = tl.zeros((BN, BM), dtype=tl.float64)
    abs_acc = tl.zeros((BN, BM), dtype=tl.float32)
    for sub_i in range(s_beg, s_end):
        pb_off = sub_i * SUB_K
        k_lo = sub_i * (2 * SUB_K)
        k_hi = k_lo + SUB_K
        pb_u8 = tl.reshape(pb_desc.load([oe, n0, pb_off]), (BN, SUB_K))

        a0_t = tl.trans(
            tl.load(a_base + (k_lo + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa0_i16 = (
            tl.reshape(pa_desc.load([oe, n0, k_lo]), (BN, SUB_K))
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_lo = (pb_u8.to(tl.int16) << 12) >> 12
        d0 = tl.dot((pa0_i16 + nib_lo).to(tl.bfloat16, bitcast=True), a0_t)
        acc += d0.to(tl.float64)
        abs_acc += tl.abs(d0)

        a1_t = tl.trans(
            tl.load(a_base + (k_hi + ok)[None, :] * sak, mask=tm[:, None], other=0.0)
        )
        pa1_i16 = (
            tl.reshape(pa_desc.load([oe, n0, k_hi]), (BN, SUB_K))
            .to(tl.bfloat16)
            .to(tl.int16, bitcast=True)
        )
        nib_hi = (pb_u8.to(tl.int16) << 8) >> 12
        d1 = tl.dot((pa1_i16 + nib_hi).to(tl.bfloat16, bitcast=True), a1_t)
        acc += d1.to(tl.float64)
        abs_acc += tl.abs(d1)

    sa_n = tl.load(sa_row_ptr + oe64 * ssae + on * ssan)
    active_split = s_beg < s_end
    bad = ((acc - acc) != 0.0) | (
        active_split & (sa_n[:, None] > 1.0) & (tl.abs(acc) < 1e-34)
    )
    acc = acc * sa_n[:, None].to(tl.float64)
    abs_scaled = abs_acc * sa_n[:, None]
    # Conservatively flag FP32 magnitude rescaling underflow into subnormal/zero
    # range (< 2^-126) so every non-flagged nonzero magnitude keeps full 24-bit
    # FP32 precision and cannot silently bypass the 2^24 conditioning guard.
    abs_underflow = (
        (abs_acc > 0.0) & (sa_n[:, None] > 0.0) & (abs_scaled < 1.17549435e-38)
    )
    bad = (
        bad
        | abs_underflow
        | ((acc - acc) != 0.0)
        | (tl.abs(acc) > 3.4028234663852886e38)
    )
    acc = tl.where(bad, float("nan"), acc)
    tl.store(
        part_ptr + sk * sps + tok_slot[:, None] * spm + on[None, :] * spn,
        tl.trans(acc),
        mask=tm[:, None],
    )
    tl.store(
        abs_ptr + sk * sas + tok_slot[:, None] * sasm + on[None, :] * sasn,
        tl.trans(abs_scaled),
        mask=tm[:, None],
    )

    # Store Band-COO contribution into the dedicated SPLIT_K slice so the reduce
    # kernel can gate cancellation checks strictly on (dc != 0.0) with zero
    # false triggers on dense channels.
    if sk == 0:
        row_band = oe64 * NUM_PN + pn
        tb = tl.load(band_off_ptr + row_band)
        te = tl.load(band_off_ptr + row_band + 1)
        dc = tl.zeros((BN, BM), dtype=tl.float32)
        if tb < te:
            dn_local = tl.arange(0, BN)
            e_offs = tl.arange(0, BLK_E)
            for base_e in range(tb, te, BLK_E):
                idx = base_e + e_offs
                em_v = idx < te
                dd = tl.load(band_dngk_ptr + idx, mask=em_v, other=0)
                dn_v = tl.where(em_v, dd >> 16, -1)
                gk_v = (dd & 0xFFFF).to(tl.int64)
                ov_v = tl.load(band_orig_ptr + idx, mask=em_v, other=0).to(
                    tl.bfloat16, bitcast=True
                )
                a_mat = tl.trans(
                    tl.load(
                        a_base + gk_v[None, :] * sak,
                        mask=tm[:, None] & em_v[None, :],
                        other=0.0,
                    )
                )
                w_mat = tl.where(
                    dn_local[:, None] == dn_v[None, :], ov_v[None, :], 0.0
                ).to(tl.bfloat16)
                dc = tl.dot(w_mat, a_mat, acc=dc)
        tl.store(
            part_ptr + SPLIT_K * sps + tok_slot[:, None] * spm + on[None, :] * spn,
            tl.trans(dc).to(tl.float64),
            mask=tm[:, None],
        )


@triton.jit
def _splitk_reduce_silu_band_kernel(
    part_ptr,
    abs_ptr,
    topk_ids_ptr,
    ic2_ptr,
    bad_cnt_ptr,
    bad_list_ptr,
    num_rows,
    i_dim,
    sps,
    spm,
    sas,
    sasm,
    scm,
    SPLIT_K: tl.constexpr,
    BN: tl.constexpr,
    HAS_DROPPED: tl.constexpr,
    MAX_BAD: tl.constexpr,
    DENSE_CANCEL_THRESH: tl.constexpr,
):
    """Per-band Split-K W13 reduce + SiLU with tile-level dense and Band-COO guards."""
    row = tl.program_id(0).to(tl.int64)
    pn = tl.program_id(1).to(tl.int64)
    if row >= num_rows:
        return
    if HAS_DROPPED:
        if tl.load(topk_ids_ptr + row) < 0:
            return
    offs = pn * BN + tl.arange(0, BN).to(tl.int64)
    base = part_ptr + row * spm
    abs_base = abs_ptr + row * sasm
    dense_g = tl.zeros((BN,), dtype=tl.float64)
    dense_u = tl.zeros((BN,), dtype=tl.float64)
    abs_g = tl.zeros((BN,), dtype=tl.float64)
    abs_u = tl.zeros((BN,), dtype=tl.float64)
    for s in tl.static_range(SPLIT_K):
        pg = tl.load(base + s * sps + offs)
        pu = tl.load(base + s * sps + i_dim + offs)
        dense_g += pg
        dense_u += pu
        abs_g += tl.load(abs_base + s * sas + offs).to(tl.float64)
        abs_u += tl.load(abs_base + s * sas + i_dim + offs).to(tl.float64)
    dc_g = tl.load(base + SPLIT_K * sps + offs)
    dc_u = tl.load(base + SPLIT_K * sps + i_dim + offs)
    g = dense_g + dc_g
    u = dense_u + dc_u
    bad = (
        ((g - g) != 0.0)
        | ((u - u) != 0.0)
        | (abs_g > DENSE_CANCEL_THRESH * tl.abs(dense_g))
        | (abs_u > DENSE_CANCEL_THRESH * tl.abs(dense_u))
        | ((dc_g != 0.0) & ((tl.abs(dense_g) + tl.abs(dc_g)) > 4096.0 * tl.abs(g)))
        | ((dc_u != 0.0) & ((tl.abs(dense_u) + tl.abs(dc_u)) > 4096.0 * tl.abs(u)))
    )
    if tl.max(bad.to(tl.int32)) != 0:
        slot = tl.atomic_add(bad_cnt_ptr, 1)
        if slot < MAX_BAD:
            tl.store(bad_list_ptr + slot, (row << 32) | pn)
    gf = g.to(tl.bfloat16).to(tl.float32)
    uf = u.to(tl.bfloat16).to(tl.float32)
    tl.store(
        ic2_ptr + row * scm + offs,
        (gf * tl.sigmoid(gf) * uf).to(tl.bfloat16),
    )


@triton.jit
def _splitk_reduce_w2_band_kernel(
    part_ptr,
    abs_ptr,
    tw_ptr,
    topk_ids_ptr,
    out_ptr,
    bad_cnt_ptr,
    bad_list_ptr,
    num_tokens,
    sps,
    spm,
    sas,
    sasm,
    stride_om,
    stride_on,
    routed_scale,
    SPLIT_K: tl.constexpr,
    TOP_K: tl.constexpr,
    BN: tl.constexpr,
    HAS_DROPPED: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
    MAX_BAD: tl.constexpr,
    DENSE_CANCEL_THRESH: tl.constexpr,
):
    """Per-band Split-K W2 reduce + weighted sum with tile-level dense and Band-COO guards."""
    tok = tl.program_id(0).to(tl.int64)
    pn = tl.program_id(1).to(tl.int64)
    if tok >= num_tokens:
        return
    offs = pn * BN + tl.arange(0, BN).to(tl.int64)
    out_acc = tl.zeros((BN,), dtype=tl.float64)
    any_bad = tl.zeros((BN,), dtype=tl.int32)
    for k in tl.static_range(TOP_K):
        slot = tok * TOP_K + k
        is_active = True if not HAS_DROPPED else (tl.load(topk_ids_ptr + slot) >= 0)
        if is_active:
            tw_f64 = tl.load(tw_ptr + slot).to(tl.float64)
            if APPLY_SCALE:
                tw_f64 = tw_f64 * tl.full((), routed_scale, dtype=tl.float64)
            if tw_f64 != 0.0:
                base = part_ptr + slot * spm
                abs_base = abs_ptr + slot * sasm
                dense_s = tl.zeros((BN,), dtype=tl.float64)
                abs_s = tl.zeros((BN,), dtype=tl.float64)
                for s in tl.static_range(SPLIT_K):
                    pv = tl.load(base + s * sps + offs)
                    dense_s += pv
                    abs_s += tl.load(abs_base + s * sas + offs).to(tl.float64)
                dc_s = tl.load(base + SPLIT_K * sps + offs)
                s_acc = dense_s + dc_s
                b = (
                    ((s_acc - s_acc) != 0.0)
                    | (abs_s > DENSE_CANCEL_THRESH * tl.abs(dense_s))
                    | (
                        (dc_s != 0.0)
                        & ((tl.abs(dense_s) + tl.abs(dc_s)) > 4096.0 * tl.abs(s_acc))
                    )
                )
                any_bad = any_bad | b.to(tl.int32)
                out_acc += s_acc * tw_f64
    if tl.max(any_bad) != 0:
        slot_b = tl.atomic_add(bad_cnt_ptr, 1)
        if slot_b < MAX_BAD:
            tl.store(bad_list_ptr + slot_b, (tok << 32) | pn)
    tl.store(
        out_ptr + tok * stride_om + offs * stride_on,
        out_acc.to(tl.float32).to(tl.bfloat16),
    )


@triton.jit
def _repair_splitk_w13_kernel(
    x_ptr,
    ic2_ptr,
    topk_ids_ptr,
    bad_cnt_ptr,
    done_cnt_ptr,
    bad_list_ptr,
    pa1_ptr,
    pb1_ptr,
    ks1_ptr,
    toff1_ptr,
    dndk1_ptr,
    orig1_ptr,
    num_tokens,
    k1_dim,
    sxm,
    sxk,
    sic2m,
    spa1e,
    spa1n,
    spa1k,
    spb1e,
    spb1n,
    spb1k,
    sks1e,
    sks1n,
    TOP_K: tl.constexpr,
    NUM_PN1_HALF: tl.constexpr,
    BN1: tl.constexpr,
    SUB_K1: tl.constexpr,
    MAX_BAD: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    PREDOT: tl.constexpr,
):
    """Parallel multi-CTA W13 repair before W2; race-free arrival reset of bad_cnt."""
    n1 = tl.load(bad_cnt_ptr)
    if n1 == 0:
        return
    pid = tl.program_id(0).to(tl.int64)
    num_tokens64 = tl.full((), num_tokens, dtype=tl.int64)
    ov1 = n1 > MAX_BAD
    tot1 = (num_tokens64 * TOP_K * NUM_PN1_HALF) if ov1 else n1.to(tl.int64)
    for i in range(pid, tot1, NUM_CTAS):
        if ov1:
            row = i // NUM_PN1_HALF
            pn1 = i % NUM_PN1_HALF
        else:
            pk = tl.load(bad_list_ptr + i)
            row = pk >> 32
            pn1 = pk & 0xFFFFFFFF
        oe = tl.load(topk_ids_ptr + row).to(tl.int64)
        if oe >= 0:
            tok = row // TOP_K
            g = _exact_recompute_band_1tok(
                x_ptr + tok * sxm,
                pa1_ptr,
                pb1_ptr,
                ks1_ptr,
                toff1_ptr,
                dndk1_ptr,
                orig1_ptr,
                oe,
                pn1,
                k1_dim,
                sxk,
                spa1e,
                spa1n,
                spa1k,
                spb1e,
                spb1n,
                spb1k,
                sks1e,
                sks1n,
                NUM_PN=2 * NUM_PN1_HALF,
                BN=BN1,
                SUB_K=SUB_K1,
                PREDOT=PREDOT,
            )
            u = _exact_recompute_band_1tok(
                x_ptr + tok * sxm,
                pa1_ptr,
                pb1_ptr,
                ks1_ptr,
                toff1_ptr,
                dndk1_ptr,
                orig1_ptr,
                oe,
                pn1 + NUM_PN1_HALF,
                k1_dim,
                sxk,
                spa1e,
                spa1n,
                spa1k,
                spb1e,
                spb1n,
                spb1k,
                sks1e,
                sks1n,
                NUM_PN=2 * NUM_PN1_HALF,
                BN=BN1,
                SUB_K=SUB_K1,
                PREDOT=PREDOT,
            )
            gf = g.to(tl.bfloat16).to(tl.float32)
            uf = u.to(tl.bfloat16).to(tl.float32)
            offs1 = pn1 * BN1 + tl.arange(0, BN1).to(tl.int64)
            tl.store(
                ic2_ptr + row * sic2m + offs1,
                (gf * tl.sigmoid(gf) * uf).to(tl.bfloat16),
            )
    if tl.atomic_add(done_cnt_ptr, 1, sem="acq_rel") == (NUM_CTAS - 1):
        tl.store(bad_cnt_ptr, 0)
        tl.store(done_cnt_ptr, 0)


@triton.jit
def _repair_splitk_w2_kernel(
    ic2_ptr,
    out_ptr,
    tw_ptr,
    topk_ids_ptr,
    bad_cnt_ptr,
    done_cnt_ptr,
    bad_list_ptr,
    pa2_ptr,
    pb2_ptr,
    ks2_ptr,
    toff2_ptr,
    dndk2_ptr,
    orig2_ptr,
    num_tokens,
    k2_dim,
    sic2m,
    sic2k,
    stride_om,
    stride_on,
    spa2e,
    spa2n,
    spa2k,
    spb2e,
    spb2n,
    spb2k,
    sks2e,
    sks2n,
    routed_scale,
    TOP_K: tl.constexpr,
    NUM_PN2: tl.constexpr,
    BN2: tl.constexpr,
    SUB_K2: tl.constexpr,
    MAX_BAD: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    PREDOT: tl.constexpr,
    APPLY_SCALE: tl.constexpr,
):
    """Parallel multi-CTA W2 repair; race-free arrival reset of bad_cnt."""
    n2 = tl.load(bad_cnt_ptr)
    if n2 == 0:
        return
    pid = tl.program_id(0).to(tl.int64)
    num_tokens64 = tl.full((), num_tokens, dtype=tl.int64)
    ov2 = n2 > MAX_BAD
    tot2 = (num_tokens64 * NUM_PN2) if ov2 else n2.to(tl.int64)
    for i in range(pid, tot2, NUM_CTAS):
        if ov2:
            tok = i // NUM_PN2
            pn2 = i % NUM_PN2
        else:
            pk = tl.load(bad_list_ptr + i)
            tok = pk >> 32
            pn2 = pk & 0xFFFFFFFF
        acc_o = tl.zeros((BN2,), dtype=tl.float64)
        for k in tl.static_range(TOP_K):
            slot = tok * TOP_K + k
            oe = tl.load(topk_ids_ptr + slot).to(tl.int64)
            if oe >= 0:
                tw_f64 = tl.load(tw_ptr + slot).to(tl.float64)
                if APPLY_SCALE:
                    tw_f64 = tw_f64 * tl.full((), routed_scale, dtype=tl.float64)
                if tw_f64 != 0.0:
                    v = _exact_recompute_band_1tok(
                        ic2_ptr + slot * sic2m,
                        pa2_ptr,
                        pb2_ptr,
                        ks2_ptr,
                        toff2_ptr,
                        dndk2_ptr,
                        orig2_ptr,
                        oe,
                        pn2,
                        k2_dim,
                        sic2k,
                        spa2e,
                        spa2n,
                        spa2k,
                        spb2e,
                        spb2n,
                        spb2k,
                        sks2e,
                        sks2n,
                        NUM_PN=NUM_PN2,
                        BN=BN2,
                        SUB_K=SUB_K2,
                        PREDOT=PREDOT,
                    )
                    acc_o += v.to(tl.float64) * tw_f64
        offs2 = pn2 * BN2 + tl.arange(0, BN2).to(tl.int64)
        tl.store(
            out_ptr + tok * stride_om + offs2 * stride_on,
            acc_o.to(tl.float32).to(tl.bfloat16),
        )
    if tl.atomic_add(done_cnt_ptr, 1, sem="acq_rel") == (NUM_CTAS - 1):
        tl.store(bad_cnt_ptr, 0)
        tl.store(done_cnt_ptr, 0)


def _launch_splitk_full_8p4(
    hidden_states: torch.Tensor,
    w1_coo: DualPlane8p4TileCOO,
    w2_coo: DualPlane8p4TileCOO,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_pad: torch.Tensor,
    bad_cnt: torch.Tensor,
    bad_list1: torch.Tensor,
    bad_list2: torch.Tensor,
    *,
    bm: int,
    bn1: int,
    bn2: int,
    sub_k1: int,
    sub_k2: int,
    routed_scaling_factor: float | None,
    has_dropped_slots: bool,
    predot_on_reval: bool,
    inplace: bool,
) -> torch.Tensor:
    assert w1_coo.tma_pa is not None and w1_coo.tma_pb is not None
    assert w2_coo.tma_pa is not None and w2_coo.tma_pb is not None
    assert w1_coo.band_offsets is not None and w1_coo.band_dngk is not None
    assert w2_coo.band_offsets is not None and w2_coo.band_dngk is not None
    num_tokens = hidden_states.shape[0]
    _, n1_dim, k1_dim = w1_coo.plane_a.shape
    _, n2_dim, k2_dim = w2_coo.plane_a.shape
    i_dim = n1_dim // 2
    top_k = topk_ids.shape[1]
    dev = hidden_states.device
    em_padded = sorted_ids.shape[0]
    num_valid = topk_ids.numel()
    sk1 = 4 if num_tokens <= 6 else 2
    sk2 = 2 if num_tokens <= 6 else 1
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    apply_scale = scale != 1.0

    # Extra slice [sk] holds exact Band-COO dc separately from dense splits [0..sk-1];
    # abs_p1 tracks pre-cancellation sum(|tile_dot * scale|) per split in FP32.
    p1 = torch.empty(
        (sk1 + 1, num_tokens * top_k, n1_dim), dtype=torch.float64, device=dev
    )
    abs_p1 = torch.empty(
        (sk1, num_tokens * top_k, n1_dim), dtype=torch.float32, device=dev
    )
    _splitk_8p4_tma_kernel[(triton.cdiv(em_padded, bm) * (n1_dim // bn1) * sk1,)](
        hidden_states,
        w1_coo.tma_pa,
        w1_coo.tma_pb,
        w1_coo.scale_row,
        w1_coo.band_offsets,
        w1_coo.band_dngk,
        w1_coo.exc_orig_i16,
        p1,
        abs_p1,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n1_dim,
        k1_dim,
        em_padded,
        num_valid,
        hidden_states.stride(0),
        hidden_states.stride(1),
        w1_coo.scale_row.stride(0),
        w1_coo.scale_row.stride(1),
        p1.stride(0),
        p1.stride(1),
        p1.stride(2),
        abs_p1.stride(0),
        abs_p1.stride(1),
        abs_p1.stride(2),
        NUM_PN=n1_dim // bn1,
        BM=bm,
        BN=bn1,
        SUB_K=sub_k1,
        SPLIT_K=sk1,
        TOP_K=top_k,
        BLK_E=32 if bn1 >= 64 else 16,
        num_warps=4,
        num_stages=3,
    )

    ic2 = torch.empty((num_tokens * top_k, i_dim), dtype=torch.bfloat16, device=dev)
    _splitk_reduce_silu_band_kernel[(num_tokens * top_k, i_dim // bn1)](
        p1,
        abs_p1,
        topk_ids,
        ic2,
        bad_cnt[0:1],
        bad_list1,
        num_tokens * top_k,
        i_dim,
        p1.stride(0),
        p1.stride(1),
        abs_p1.stride(0),
        abs_p1.stride(1),
        ic2.stride(0),
        SPLIT_K=sk1,
        BN=bn1,
        HAS_DROPPED=True,
        MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
        DENSE_CANCEL_THRESH=_SPLITK_DENSE_CANCEL_GUARD,
        num_warps=2,
    )

    # Parallel multi-CTA repair of any flagged W13 bands BEFORE W2 so W2 runs at
    # full speed on exact ic2 and hidden_states is safe for zero-copy inplace=True.
    _repair_splitk_w13_kernel[(_SPLITK_REPAIR_CTAS,)](
        hidden_states,
        ic2,
        topk_ids,
        bad_cnt[0:1],
        bad_cnt[2:3],
        bad_list1,
        w1_coo.plane_a,
        w1_coo.plane_b,
        w1_coo.kshift_row,
        w1_coo.tile_offsets,
        w1_coo.exc_dndk,
        w1_coo.exc_orig_i16,
        num_tokens,
        k1_dim,
        hidden_states.stride(0),
        hidden_states.stride(1),
        ic2.stride(0),
        w1_coo.plane_a.stride(0),
        w1_coo.plane_a.stride(1),
        w1_coo.plane_a.stride(2),
        w1_coo.plane_b.stride(0),
        w1_coo.plane_b.stride(1),
        w1_coo.plane_b.stride(2),
        w1_coo.kshift_row.stride(0),
        w1_coo.kshift_row.stride(1),
        TOP_K=top_k,
        NUM_PN1_HALF=i_dim // bn1,
        BN1=bn1,
        SUB_K1=sub_k1,
        MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
        NUM_CTAS=_SPLITK_REPAIR_CTAS,
        PREDOT=predot_on_reval,
        num_warps=4,
        num_stages=1,
    )

    if sk2 == 1:
        # At M=7..8, W2 already has 33% more N-bands than W13, so fast-band W2 +
        # FP32 Triton reduction avoids Split-K partial bandwidth on both correlated
        # and uniform routing distributions while preserving FP32 cross-expert sums.
        ic3 = torch.empty((num_tokens, top_k, n2_dim), dtype=torch.float32, device=dev)
        _launch_fast_band_stage(
            ic2,
            w2_coo,
            ic3,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            bad_cnt[1:2],
            bad_list2,
            n_dim=n2_dim,
            k_dim=k2_dim,
            em_padded=em_padded,
            num_valid=num_valid,
            sub_k=sub_k2,
            bm=bm,
            bn=bn2,
            gm=4,
            num_warps=4,
            num_stages=2,
            top_k=1,
            mul_w=True,
            zero_inactive=True,
            predot_on_reval=predot_on_reval,
            is_hopper_cuda=True,
            routed_scaling_factor=routed_scaling_factor,
        )
        return _reduce_expert_partials(
            ic3,
            hidden_states if inplace else None,
        )

    p2 = torch.empty(
        (sk2 + 1, num_tokens * top_k, n2_dim), dtype=torch.float64, device=dev
    )
    abs_p2 = torch.empty(
        (sk2, num_tokens * top_k, n2_dim), dtype=torch.float32, device=dev
    )
    _splitk_8p4_tma_kernel[(triton.cdiv(em_padded, bm) * (n2_dim // bn2) * sk2,)](
        ic2,
        w2_coo.tma_pa,
        w2_coo.tma_pb,
        w2_coo.scale_row,
        w2_coo.band_offsets,
        w2_coo.band_dngk,
        w2_coo.exc_orig_i16,
        p2,
        abs_p2,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n2_dim,
        k2_dim,
        em_padded,
        num_valid,
        ic2.stride(0),
        ic2.stride(1),
        w2_coo.scale_row.stride(0),
        w2_coo.scale_row.stride(1),
        p2.stride(0),
        p2.stride(1),
        p2.stride(2),
        abs_p2.stride(0),
        abs_p2.stride(1),
        abs_p2.stride(2),
        NUM_PN=n2_dim // bn2,
        BM=bm,
        BN=bn2,
        SUB_K=sub_k2,
        SPLIT_K=sk2,
        TOP_K=1,
        BLK_E=32 if bn2 >= 64 else 16,
        num_warps=4,
        num_stages=2,
    )

    out = (
        hidden_states
        if inplace
        else torch.empty((num_tokens, n2_dim), dtype=torch.bfloat16, device=dev)
    )
    _splitk_reduce_w2_band_kernel[(num_tokens, n2_dim // bn2)](
        p2,
        abs_p2,
        topk_weights,
        topk_ids,
        out,
        bad_cnt[1:2],
        bad_list2,
        num_tokens,
        p2.stride(0),
        p2.stride(1),
        abs_p2.stride(0),
        abs_p2.stride(1),
        out.stride(0),
        out.stride(1),
        scale,
        SPLIT_K=sk2,
        TOP_K=top_k,
        BN=bn2,
        HAS_DROPPED=True,
        APPLY_SCALE=apply_scale,
        MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
        DENSE_CANCEL_THRESH=_SPLITK_DENSE_CANCEL_GUARD,
        num_warps=2,
    )

    _repair_splitk_w2_kernel[(_SPLITK_REPAIR_CTAS,)](
        ic2,
        out,
        topk_weights,
        topk_ids,
        bad_cnt[1:2],
        bad_cnt[3:4],
        bad_list2,
        w2_coo.plane_a,
        w2_coo.plane_b,
        w2_coo.kshift_row,
        w2_coo.tile_offsets,
        w2_coo.exc_dndk,
        w2_coo.exc_orig_i16,
        num_tokens,
        k2_dim,
        ic2.stride(0),
        ic2.stride(1),
        out.stride(0),
        out.stride(1),
        w2_coo.plane_a.stride(0),
        w2_coo.plane_a.stride(1),
        w2_coo.plane_a.stride(2),
        w2_coo.plane_b.stride(0),
        w2_coo.plane_b.stride(1),
        w2_coo.plane_b.stride(2),
        w2_coo.kshift_row.stride(0),
        w2_coo.kshift_row.stride(1),
        scale,
        TOP_K=top_k,
        NUM_PN2=n2_dim // bn2,
        BN2=bn2,
        SUB_K2=sub_k2,
        MAX_BAD=_FAST_BAND_MAX_REPAIR_LIST,
        NUM_CTAS=_SPLITK_REPAIR_CTAS,
        PREDOT=predot_on_reval,
        APPLY_SCALE=apply_scale,
        num_warps=4,
        num_stages=1,
    )
    return out


def bispec_full_moe_forward(
    hidden_states: torch.Tensor,
    w1_coo: DualPlane8p4TileCOO,
    w2_coo: DualPlane8p4TileCOO,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    inplace: bool = False,
    expected_unique_experts: int | None = None,
    coo_mode: int = 2,
    routed_scaling_factor: float | None = None,
    has_dropped_slots: bool = True,
) -> torch.Tensor:
    """Execute 1.5-byte full-view MoE forward over lossless 8+4+COO weights.

    - ``coo_mode=1``: unconditional pre-dot BF16 tile restoration before ``tl.dot``
      (never enters fast-band post-loop Band-COO or Split-K).
    - ``coo_mode=2`` (default): zeros exceptional dense slots and on eligible SM89+
      fast-band kernels sums dense products across K before adding exact BF16
      Band-COO products, with selective dense-vs-COO cancellation, Split-K
      (``M <= 8``: ``(4, 2)`` for ``M <= 6``, W13 ``sk=2`` + W2 fast-band for
      ``7 <= M <= 8``) 53-bit FP64 accumulation of standalone ``SUB_K`` FP32 tile
      products + pre-cancellation FP32 ``|tile_dot * scale|`` guarded at
      ``2^24 * (1 - 2^-16)`` in the reducers (triggering ordered FP32 repair for
      every channel with exact ``sum(|tile_dot * scale|) > 2^24 * |dense_sum|`` and
      bounding unrepaired FP64 split-reduction rounding relative to exact summation
      of the ``K / SUB_K <= 64`` FP32 tile products to
      ``<= (K / SUB_K) * 2^-29 <= 2^-23``, ``< 2^-15`` BF16 ULP), and high-scale
      underflow repair (falling back to ``coo_mode=1`` pre-dot restoration when
      fast-band execution is unavailable).

    Numerical contract (IEEE-754 FP32 GEMM/partials):
      Reconstructs lossless BF16 weights with standard IEEE-754 FP32 Tensor Core
      GEMM accumulators (matching upstream SGLang ``fused_experts_impl``) and widens
      ``topk_weights`` directly to FP64 before combining with
      ``routed_scaling_factor``. Ordinary pre-dot, fast-band, and ``M=7..8`` hybrid
      W2 dispatches materialize FP32 weighted expert partials followed by FP64
      cross-expert reduction before the final BF16 cast, whereas the fused
      ``M <= 6`` Hopper Split-K W2 path (and its repair kernel) retains weighted
      expert products in FP64 directly through cross-expert accumulation before
      casting to FP32 and BF16.
    """
    if coo_mode not in (1, 2):
        raise ValueError(f"coo_mode must be 1 or 2, got {coo_mode}")
    dev = hidden_states.device
    _validate_packed_dual_plane(w1_coo, "w1_coo", dev)
    _validate_packed_dual_plane(w2_coo, "w2_coo", dev)
    num_experts, n1_dim, k1_dim, n2_dim, k2_dim = _validate_moe_projection_shapes(
        w1_coo.plane_a, w2_coo.plane_a
    )
    topk_weights, topk_ids = _validate_moe_routing_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        expected_k_dim=k1_dim,
        expected_out_dim=n2_dim,
        inplace=inplace,
    )
    if inplace:
        _validate_inplace_weight_non_overlap(hidden_states, w1_coo, "w1_coo")
        _validate_inplace_weight_non_overlap(hidden_states, w2_coo, "w2_coo")
    num_tokens = hidden_states.shape[0]
    top_k = topk_ids.shape[1]
    if num_tokens == 0:
        return (
            hidden_states
            if inplace
            else torch.empty((0, n2_dim), dtype=hidden_states.dtype, device=dev)
        )

    sm80 = is_sm80_or_below(dev)
    use_u8_ptr = needs_u8_e4m3_ptr(dev)
    sub_k1, bm1, bn1, gm1, nw1, ns1 = select_full_moe_tile(
        num_tokens=num_tokens,
        top_k=top_k,
        expected_unique_experts=expected_unique_experts,
        num_experts=num_experts,
        w_coo=w1_coo,
        is_sm80=sm80,
    )
    sub_k2, bm2, bn2, gm2, nw2, ns2 = select_full_moe_tile(
        num_tokens=num_tokens,
        top_k=top_k,
        expected_unique_experts=expected_unique_experts,
        num_experts=num_experts,
        w_coo=w2_coo,
        is_sm80=sm80,
    )

    sorted_ids, expert_ids, num_tokens_post_pad = _align_moe_blocks(
        topk_ids, bm1, num_experts
    )
    em_padded = sorted_ids.shape[0]
    num_valid = topk_ids.numel()

    can_fast_band = (
        coo_mode == 2
        and w1_coo.tile_kmask is not None
        and w2_coo.tile_kmask is not None
        and not use_u8_ptr
        and n1_dim == 2 * k2_dim
        and (n1_dim % bn1 == 0)
        and (n2_dim % bn2 == 0)
        and w1_coo.subfloor_u15 == 0
        and w1_coo.half_block == sub_k1
        and (k1_dim % (2 * sub_k1) == 0)
        and (k1_dim < 32767)
        and w1_coo.band_offsets is not None
        and w1_coo.band_dngk is not None
        and w2_coo.subfloor_u15 == 0
        and w2_coo.half_block == sub_k2
        and (k2_dim % (2 * sub_k2) == 0)
        and (k2_dim < 32767)
        and w2_coo.band_offsets is not None
        and w2_coo.band_dngk is not None
    )

    if can_fast_band:
        is_hopper_cuda = (not sm80) and (torch.version.hip is None)
        predot_on_reval = False
        bad_cnt, bad_list1, bad_list2 = _get_repair_scratch(dev)
        if (
            num_tokens <= 8
            and is_hopper_cuda
            and bm1 == 16
            and bm2 == 16
            and w1_coo.tma_pa is not None
            and w1_coo.tma_pb is not None
            and w2_coo.tma_pa is not None
            and w2_coo.tma_pb is not None
            and ((n1_dim // 2) % bn1 == 0)
            and (k1_dim // (2 * sub_k1)) >= 4
            and (k2_dim // (2 * sub_k2)) >= 2
        ):
            return _launch_splitk_full_8p4(
                hidden_states,
                w1_coo,
                w2_coo,
                topk_weights,
                topk_ids,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                bad_cnt,
                bad_list1,
                bad_list2,
                bm=bm1,
                bn1=bn1,
                bn2=bn2,
                sub_k1=sub_k1,
                sub_k2=sub_k2,
                routed_scaling_factor=routed_scaling_factor,
                has_dropped_slots=has_dropped_slots,
                predot_on_reval=predot_on_reval,
                inplace=inplace,
            )

        ic1 = torch.empty(
            (num_tokens * top_k, n1_dim), dtype=torch.bfloat16, device=dev
        )
        _launch_fast_band_stage(
            hidden_states,
            w1_coo,
            ic1,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            bad_cnt[0:1],
            bad_list1,
            n_dim=n1_dim,
            k_dim=k1_dim,
            em_padded=em_padded,
            num_valid=num_valid,
            sub_k=sub_k1,
            bm=bm1,
            bn=bn1,
            gm=gm1,
            num_warps=nw1,
            num_stages=ns1,
            top_k=top_k,
            mul_w=False,
            zero_inactive=False,
            predot_on_reval=predot_on_reval,
            is_hopper_cuda=is_hopper_cuda,
        )
        ic2 = torch.empty(
            (num_tokens * top_k, k2_dim), dtype=torch.bfloat16, device=dev
        )
        silu_and_mul(ic1, ic2)
        if bm2 != bm1:
            sorted_ids, expert_ids, num_tokens_post_pad = _align_moe_blocks(
                topk_ids, bm2, num_experts
            )
            em_padded = sorted_ids.shape[0]
        ic3 = torch.empty((num_tokens, top_k, n2_dim), dtype=torch.float32, device=dev)
        _launch_fast_band_stage(
            ic2,
            w2_coo,
            ic3,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            bad_cnt[1:2],
            bad_list2,
            n_dim=n2_dim,
            k_dim=k2_dim,
            em_padded=em_padded,
            num_valid=num_valid,
            sub_k=sub_k2,
            bm=bm2,
            bn=bn2,
            gm=gm2,
            num_warps=nw2,
            num_stages=ns2,
            top_k=1,
            mul_w=True,
            zero_inactive=True,
            predot_on_reval=predot_on_reval,
            is_hopper_cuda=is_hopper_cuda,
            routed_scaling_factor=routed_scaling_factor,
        )
        return _reduce_expert_partials(
            ic3,
            hidden_states if inplace else None,
        )

    ic1 = torch.empty((num_tokens, top_k, n1_dim), dtype=torch.bfloat16, device=dev)
    _launch_full_8p4_gemm(
        hidden_states,
        w1_coo,
        ic1,
        topk_weights,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n_dim=n1_dim,
        k_dim=k1_dim,
        em_padded=em_padded,
        num_valid=num_valid,
        sub_k=sub_k1,
        bm=bm1,
        bn=bn1,
        gm=gm1,
        num_warps=nw1,
        num_stages=ns1,
        mul_w=False,
        top_k=top_k,
        coo_mode=coo_mode,
        use_u8_ptr=use_u8_ptr,
        zero_inactive=False,
    )
    ic2 = torch.empty((num_tokens * top_k, k2_dim), dtype=torch.bfloat16, device=dev)
    silu_and_mul(ic1.view(-1, n1_dim), ic2)

    if bm2 != bm1:
        sorted_ids, expert_ids, num_tokens_post_pad = _align_moe_blocks(
            topk_ids, bm2, num_experts
        )
        em_padded = sorted_ids.shape[0]

    ic3 = torch.empty((num_tokens, top_k, n2_dim), dtype=torch.float32, device=dev)
    _launch_full_8p4_gemm(
        ic2,
        w2_coo,
        ic3,
        topk_weights,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        n_dim=n2_dim,
        k_dim=k2_dim,
        em_padded=em_padded,
        num_valid=num_valid,
        sub_k=sub_k2,
        bm=bm2,
        bn=bn2,
        gm=gm2,
        num_warps=nw2,
        num_stages=ns2,
        mul_w=True,
        top_k=1,
        coo_mode=coo_mode,
        use_u8_ptr=use_u8_ptr,
        zero_inactive=True,
        routed_scaling_factor=routed_scaling_factor,
    )
    return _reduce_expert_partials(
        ic3,
        hidden_states if inplace else None,
    )


@torch.no_grad()
def warmup_bispec_moe_kernels(
    w1_coo: DualPlane8p4TileCOO,
    w2_coo: DualPlane8p4TileCOO,
    *,
    top_k: int = 8,
    coo_mode: int = 2,
    full_m_buckets: tuple[int, ...] = (4, 16, 360, 860),
    narrow_m_buckets: tuple[int, ...] = (16, 32, 64, 128),
    narrow_k_active: int | None = None,
    include_narrow: bool = True,
) -> None:
    """Pre-warm Full8p4 and Narrow1B Triton kernels across BM tiers at load time."""
    if not w1_coo.plane_a.is_cuda:
        return
    dev = w1_coo.plane_a.device
    num_experts, _, k1_dim = w1_coo.plane_a.shape
    tk = min(int(top_k), num_experts)

    for m_w in full_m_buckets:
        x_w = torch.zeros((m_w, k1_dim), dtype=torch.bfloat16, device=dev)
        tw_w = torch.full((m_w, tk), 1.0 / tk, dtype=torch.float32, device=dev)
        ti_w = (
            torch.arange(m_w * tk, dtype=torch.int32, device=dev) % num_experts
        ).view(m_w, tk)
        bispec_full_moe_forward(
            x_w,
            w1_coo,
            w2_coo,
            tw_w,
            ti_w,
            coo_mode=coo_mode,
            has_dropped_slots=True,
        )

    if include_narrow:
        u_narrow = min(num_experts, max(tk, 32))
        for m_w in narrow_m_buckets:
            x_w = torch.zeros((m_w, k1_dim), dtype=torch.bfloat16, device=dev)
            tw_w = torch.full((m_w, tk), 1.0 / tk, dtype=torch.float32, device=dev)
            ti_w = (
                torch.arange(m_w * tk, dtype=torch.int32, device=dev) % u_narrow
            ).view(m_w, tk)
            bispec_narrow_moe_forward(
                x_w,
                w1_coo.plane_a,
                w1_coo.scale_row,
                w2_coo.plane_a,
                w2_coo.scale_row,
                tw_w,
                ti_w,
                expected_unique_experts=u_narrow,
                has_dropped_slots=True,
                k_active=narrow_k_active,
            )
