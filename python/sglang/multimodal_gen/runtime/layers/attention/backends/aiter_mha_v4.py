# SPDX-License-Identifier: Apache-2.0
"""gfx950 AITER MHA v4, prepared GQA key/value tensors and Sol-Attn.

The standard AITER backend also uses the BF16 packed call and LSE merge.
Keep the v4 capability check and per-device caches shared by both paths.
"""

import functools
import importlib
import inspect
import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER_GFX95


def _load_mha_v4(enabled: bool):
    """aiter's MHA v4 module when its gfx950 BF16 kernel is safe to use.

    MHA v4 is 8-9% faster than fmha v3 (flash_attn_func) at MiniMax-H3's MI350X
    shapes; both are BF16 flash attention with FP32 softmax and accumulation.
    Before ROCm/aiter#6841 it had RAW races: on 8 MI350X about 1 call in 800
    returned wrong rows (up to 0.25 off), so outputs varied run to run. That
    change also dropped ``sparse`` from ``_check_lse_capable``, which tells the
    builds apart.
    """
    if not enabled:
        return None
    try:
        from aiter.ops import mha_v4
    except ImportError:
        return None
    try:
        racy = "sparse" in inspect.signature(mha_v4._check_lse_capable).parameters
    except AttributeError:  # gone in later aiter, after the fix
        racy = False
    return None if racy else mha_v4


_MHA_V4 = _load_mha_v4(USE_AITER_GFX95)

_MHA_V4_SUPPORTED_FORMATS = frozenset(
    {"bf16", "bf16fp8", "i8fp8", "fp8", "mxfp8", "mxfp6", "mxfp6_all", "f6f4", "mxfp4"}
)
_MHA_V4_SOL_SUPPORTED_FORMATS = _MHA_V4_SUPPORTED_FORMATS
_MHA_V4_SOL_MIN_SEQLEN = 1024
_MHA_V4_ALLOWED_GQA_RATIOS = frozenset({1, 2, 4, 8, 16})
# Pinned gfx950 fmha_v4_fwd.csv Sol-Attn LUT capacities per default block geometry:
# (tile_m, tile_n, max_kv_blocks). Checked before allocation so oversize requests
# cleanly fall back to dense MHA v4 instead of failing at kernel launch.
_MHA_V4_SOL_FORMAT_LIMITS: dict[str, tuple[int, int, int]] = {
    "bf16": (256, 64, 8192),
    "bf16fp8": (256, 64, 8192),
    "fp8": (256, 128, 7680),
    "i8fp8": (256, 128, 65536),
    "mxfp8": (256, 128, 65536),
    "mxfp6": (256, 128, 65536),
    "mxfp6_all": (256, 128, 65536),
    "f6f4": (256, 128, 65536),
    "mxfp4": (256, 128, 65536),
}
_MHA_V4_SOL_64X64_MAX_KV_BLOCKS = 65536


@triton.jit
def _pack_sol_bitmap_kernel(
    mask_ptr,
    bitmap_ptr,
    num_work_items,
    num_kv_blocks,
    bitmap_ds,
    BLOCK_W: tl.constexpr,
):
    """Pack ``[num_work_items, num_kv_blocks]`` bool mask into ``uint32`` bitmap
    with out-of-range tail bits set to 1 (matching AITER ``sol_prepare``) and
    zero intermediate tensor allocations."""
    work_id = tl.program_id(0).to(tl.int64)
    w_offs = tl.program_id(1).to(tl.int64) * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < bitmap_ds
    word = tl.zeros((BLOCK_W,), dtype=tl.uint32)
    base_k = w_offs * 32
    row_base = work_id * num_kv_blocks
    for b in tl.static_range(32):
        k = base_k + b
        in_range = w_mask & (k < num_kv_blocks)
        bit = tl.load(mask_ptr + row_base + k, mask=in_range, other=True)
        word = word | (bit.to(tl.uint32) << b)
    tl.store(bitmap_ptr + work_id * bitmap_ds + w_offs, word, mask=w_mask)


def _pack_sol_block_bitmap(
    block_attn_mask: torch.Tensor,
    *,
    num_work_items: int,
    num_kv_blocks: int,
    tile_n: int,
) -> torch.Tensor:
    bitmap_ds = (tile_n // 32) * ((num_kv_blocks + tile_n - 1) // tile_n)
    bits = block_attn_mask.contiguous().reshape(num_work_items, num_kv_blocks)
    bitmap = torch.empty(
        (num_work_items, bitmap_ds), device=bits.device, dtype=torch.uint32
    )
    block_w = 64
    grid = (num_work_items, triton.cdiv(bitmap_ds, block_w))
    _pack_sol_bitmap_kernel[grid](
        bits,
        bitmap,
        num_work_items,
        num_kv_blocks,
        bitmap_ds,
        BLOCK_W=block_w,
        num_warps=2,
    )
    return bitmap


@functools.lru_cache(maxsize=1)
def _load_mha_v4_sol_helpers():
    """Return the AITER Sol-Attn helper module when the build supports Sol-Attn."""
    if _MHA_V4 is None or not USE_AITER_GFX95:
        return None
    if not (hasattr(_MHA_V4, "sol_prepare") and hasattr(_MHA_V4, "MHA_V4_SOL_MODE")):
        return None
    try:
        mod = importlib.import_module(_MHA_V4.sol_prepare.__module__)
    except ImportError:
        return None
    required = (
        "_sol_attn_pool_q",
        "_sol_attn_route",
        "_sol_attn_pool_reuse_descale",
        "_sol_attn_pool_kernel_ok",
        "_sol_attn_pool_mx",
        "_sol_attn_pool_packed_k",
        "_sol_attn_pool_fp6_p_v",
        "_sol_attn_pack_k",
        "_sol_attn_pad_to_tile",
        "_sol_attn_pad_scale_rows",
        "_e8m0_quantize",
        "_e8m0_dequantize",
        "block_attn_mask_to_ragged_lut",
    )
    if not all(hasattr(mod, name) for name in required):
        return None
    return mod


_MHA_V4_SOL_KV_SPLIT_FORMATS = frozenset({"bf16", "bf16fp8", "fp8"})
_MHA_V4_MAX_TENSOR_BYTES = (1 << 32) - 1
_MHA_V4_SOL_MAX_TOTAL_LUT_ENTRIES = (1 << 31) - 1


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "num_blocks",
        "x_stride_b",
        "x_stride_s",
        "x_stride_h",
        "s_stride_b",
        "s_stride_h",
        "s_stride_s",
        "o_stride_b",
        "o_stride_blk",
        "o_stride_h",
    ]
)
def _sol_attn_pool_e8m0_kernel(
    x_ptr,
    s_ptr,
    out_ptr,
    seqlen,
    num_blocks,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    s_stride_b,
    s_stride_h,
    s_stride_s,
    o_stride_b,
    o_stride_blk,
    o_stride_h,
    BLOCK_T: tl.constexpr,
    CHUNK_T: tl.constexpr,
    D: tl.constexpr,
):
    """Fused E8M0 dequantize + block-mean pool without materializing an FP32 copy.

    Matches AITER ``_e8m0_dequantize`` (``torch.exp2(scale.float() - 127)``) across
    all 256 uint8 exponents: ``0 -> 2^-127``, ``1..254 -> 2^(ev-127)``, ``255 -> +inf``.
    """
    blk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    t0 = blk * BLOCK_T
    valid_cnt = tl.minimum(BLOCK_T, seqlen - t0)
    d = tl.arange(0, D)
    g = d // 32
    acc = tl.zeros((D,), dtype=tl.float32)
    x_base = x_ptr + b * x_stride_b + h * x_stride_h
    s_base = s_ptr + b * s_stride_b + h * s_stride_h
    for off in tl.static_range(0, BLOCK_T, CHUNK_T):
        t = t0 + off + tl.arange(0, CHUNK_T)
        m = t < seqlen
        t64 = t.to(tl.int64)
        xv = tl.load(
            x_base + t64[:, None] * x_stride_s + d[None, :],
            mask=m[:, None],
            other=0.0,
        ).to(tl.float32)
        ev = tl.load(
            s_base + t64[:, None] * s_stride_s + g[None, :],
            mask=m[:, None],
            other=127,
        ).to(tl.int32)
        sc = tl.where(
            ev == 0,
            5.877471754111438e-39,
            tl.where(
                ev == 255,
                float("inf"),
                (ev << 23).to(tl.float32, bitcast=True),
            ),
        )
        acc += tl.sum(tl.where(m[:, None], xv * sc, 0.0), axis=0)
    mean = acc / valid_cnt.to(tl.float32)
    tl.store(out_ptr + b * o_stride_b + blk * o_stride_blk + h * o_stride_h + d, mean)


def _sol_attn_pool_e8m0(
    sol_mod, x_q: torch.Tensor, x_s: torch.Tensor, block_t: int
) -> torch.Tensor:
    """Fused E8M0 dequantize + block-mean pool ``[B, nblk, H, D]`` fp32.

    Replaces ``_sol_attn_block_mean(_e8m0_dequantize(x_q, x_s), block_t)`` with
    zero full-sequence FP32 temporary (~2 GiB saved & 6x-9x faster at 30s).
    """
    batch, seqlen, heads, dim = x_q.shape
    if batch == 0 or seqlen == 0 or heads == 0:
        nblk = (seqlen + block_t - 1) // block_t if seqlen > 0 else 0
        return torch.empty(
            (batch, nblk, heads, dim), dtype=torch.float32, device=x_q.device
        )
    if (
        x_q.is_cuda
        and x_s.is_cuda
        and x_s.device == x_q.device
        and x_q.ndim == 4
        and x_s.ndim == 4
        and x_s.shape[0] == batch
        and x_q.stride(-1) == 1
        and x_s.stride(-1) == 1
        and x_s.dtype == torch.uint8
        and dim == 128
        and x_s.shape[-1] == dim // 32
        and block_t in (64, 128, 256)
    ):
        if x_s.shape[1] >= seqlen and x_s.shape[2] == heads:
            sb, ss, sh = x_s.stride(0), x_s.stride(1), x_s.stride(2)
        elif x_s.shape[1] == heads and x_s.shape[2] >= seqlen:
            sb, sh, ss = x_s.stride(0), x_s.stride(1), x_s.stride(2)
        else:
            sb = sh = ss = -1
        if sb >= 0:
            nblk = (seqlen + block_t - 1) // block_t
            out = torch.empty(
                (batch, nblk, heads, dim), dtype=torch.float32, device=x_q.device
            )
            _sol_attn_pool_e8m0_kernel[(nblk, heads, batch)](
                x_q,
                x_s,
                out,
                seqlen,
                nblk,
                x_q.stride(0),
                x_q.stride(1),
                x_q.stride(2),
                sb,
                sh,
                ss,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                BLOCK_T=block_t,
                CHUNK_T=32,
                D=dim,
                num_warps=4,
            )
            return out
    return _sol_attn_block_mean_zero_sync(sol_mod._e8m0_dequantize(x_q, x_s), block_t)


@triton.jit(
    do_not_specialize=[
        "seqlen",
        "x_stride_b",
        "x_stride_s",
        "x_stride_h",
        "s_stride_b",
        "s_stride_h",
        "o_stride_b",
        "o_stride_blk",
        "o_stride_h",
    ]
)
def _sol_attn_pool_bf16_kernel(
    x_ptr,
    shift_ptr,
    out_ptr,
    seqlen,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    s_stride_b,
    s_stride_h,
    o_stride_b,
    o_stride_blk,
    o_stride_h,
    HAS_SHIFT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHUNK_T: tl.constexpr,
    D: tl.constexpr,
):
    """Fused zero-sync BF16 block-mean pool with optional per-head shift subtraction.

    Accumulates directly in FP32 registers without materializing a full-sequence
    FP32 temporary in HBM.
    """
    blk = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)
    t0 = blk * BLOCK_T
    valid_cnt = tl.minimum(BLOCK_T, seqlen - t0)
    d = tl.arange(0, D)
    acc = tl.zeros((D,), dtype=tl.float32)
    x_base = x_ptr + b * x_stride_b + h * x_stride_h
    for off in tl.static_range(0, BLOCK_T, CHUNK_T):
        t = t0 + off + tl.arange(0, CHUNK_T)
        m = t < seqlen
        t64 = t.to(tl.int64)
        xv = tl.load(
            x_base + t64[:, None] * x_stride_s + d[None, :],
            mask=m[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(xv, axis=0)
    mean = acc / valid_cnt.to(tl.float32)
    if HAS_SHIFT:
        sh = tl.load(shift_ptr + b * s_stride_b + h * s_stride_h + d).to(tl.float32)
        mean = mean - sh
    tl.store(
        out_ptr + b * o_stride_b + blk * o_stride_blk + h * o_stride_h + d,
        mean.to(tl.bfloat16),
    )


def _sol_attn_pool_bf16(
    x: torch.Tensor,
    block_t: int,
    shift: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync fused BF16 block-mean pool ``[B, nblk, H, D]`` bf16."""
    batch, seqlen, heads, dim = x.shape
    if batch == 0 or seqlen == 0 or heads == 0:
        nblk = (seqlen + block_t - 1) // block_t if seqlen > 0 else 0
        return torch.empty(
            (batch, nblk, heads, dim), dtype=torch.bfloat16, device=x.device
        )
    if (
        x.is_cuda
        and x.ndim == 4
        and x.dtype == torch.bfloat16
        and x.stride(-1) == 1
        and dim == 128
        and block_t in (64, 128, 256)
        and (
            shift is None
            or (
                shift.is_cuda
                and shift.device == x.device
                and shift.ndim == 3
                and shift.shape == (batch, heads, dim)
                and shift.stride(-1) == 1
            )
        )
    ):
        nblk = (seqlen + block_t - 1) // block_t
        out = torch.empty(
            (batch, nblk, heads, dim), dtype=torch.bfloat16, device=x.device
        )
        has_shift = shift is not None
        s_ptr = shift if has_shift else x
        sb = shift.stride(0) if has_shift else 0
        sh = shift.stride(1) if has_shift else 0
        _sol_attn_pool_bf16_kernel[(nblk, heads, batch)](
            x,
            s_ptr,
            out,
            seqlen,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            sb,
            sh,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HAS_SHIFT=has_shift,
            BLOCK_T=block_t,
            CHUNK_T=32,
            D=dim,
            num_warps=4,
        )
        return out
    pooled = _sol_attn_block_mean_zero_sync(x.float(), block_t)
    if shift is not None:
        pooled = pooled - shift.float().unsqueeze(1)
    return pooled.to(torch.bfloat16)


def _mha_v4_format_supported_by_aiter(fmt: str) -> bool:
    if _MHA_V4 is None:
        return False
    if fmt == "mxfp8":
        return all(
            hasattr(_MHA_V4, attr)
            for attr in ("quantize_mxfp8_q", "quantize_mxfp8_k", "quantize_fp8")
        )
    if fmt == "fp8":
        return hasattr(_MHA_V4, "quantize_fp8_rotated") and hasattr(
            _MHA_V4, "quantize_fp8"
        )
    if fmt == "i8fp8":
        return hasattr(_MHA_V4, "quantize_int8") and hasattr(_MHA_V4, "quantize_fp8")
    if fmt == "bf16fp8":
        return hasattr(_MHA_V4, "quantize_fp8")
    if fmt == "mxfp4":
        return all(
            hasattr(_MHA_V4, attr)
            for attr in (
                "quantize_mxfp4_q",
                "quantize_mxfp4_k",
                "quantize_v_mxfp4_fp6_p",
                "mxfp4_k_view",
                "mxfp4_v_view",
            )
        )
    if fmt in _MHA_V4_MX6_FORMATS:
        base_ok = all(
            hasattr(_MHA_V4, attr)
            for attr in (
                "quantize_mxfp6_q",
                "quantize_mxfp6_k",
                "mxfp6_k_view",
                "mha_v4_mx_producers",
            )
        )
        if not base_ok:
            return False
        if fmt == "f6f4":
            return hasattr(_MHA_V4, "quantize_v_mxfp4_fp6_p") and hasattr(
                _MHA_V4, "mxfp4_v_view"
            )
        if fmt == "mxfp6_all":
            return hasattr(_MHA_V4, "quantize_v_mxfp6_fp6_p")
        return hasattr(_MHA_V4, "quantize_v_fp8")
    return True


def _mha_v4_tensor_byte_span(t: torch.Tensor) -> int:
    """Maximum byte span touched by a 4D ``[B, S, H, D]`` view in AITER ASM."""
    if t.numel() == 0:
        return 0
    max_elem_offset = sum(
        (size - 1) * stride for size, stride in zip(t.shape, t.stride())
    )
    return (max_elem_offset + 1) * t.element_size()


def _mha_v4_sol_max_kv_blocks(
    fmt: str, block_tile: tuple[int, int] | None = None
) -> int:
    if block_tile == (64, 64):
        return _MHA_V4_SOL_64X64_MAX_KV_BLOCKS
    return _MHA_V4_SOL_FORMAT_LIMITS[fmt][2]


def _mha_v4_sol_max_seqlen_k(
    fmt: str,
    tile_n: int | None = None,
    block_tile: tuple[int, int] | None = None,
) -> int:
    _, default_tn, _ = _MHA_V4_SOL_FORMAT_LIMITS[fmt]
    max_blocks = _mha_v4_sol_max_kv_blocks(fmt, block_tile)
    tn = (
        block_tile[1]
        if block_tile is not None
        else (default_tn if tile_n is None else tile_n)
    )
    return max_blocks * tn


def _mha_v4_sol_seqlen_supported(
    fmt: str,
    seqlen_k: int,
    tile_n: int | None = None,
    block_tile: tuple[int, int] | None = None,
) -> bool:
    if seqlen_k < _MHA_V4_SOL_MIN_SEQLEN:
        return False
    if fmt in _MHA_V4_SOL_KV_SPLIT_FORMATS:
        return True
    return seqlen_k <= _mha_v4_sol_max_seqlen_k(fmt, tile_n, block_tile)


def _mha_v4_sol_launch_bytes_fit(
    batch: int,
    seqlen_q: int,
    heads_q: int,
    seqlen_k: int,
    heads_kv: int,
    head_dim: int,
    fmt: str,
    tile_n: int | None = None,
    block_tile: tuple[int, int] | None = None,
) -> bool:
    """Verify operand spans stay within AITER's 4 GiB addressing limit and
    worst-case aggregate LUT entries fit signed int32 offsets."""
    default_tm, default_tn, _ = _MHA_V4_SOL_FORMAT_LIMITS[fmt]
    eff_tm = block_tile[0] if block_tile is not None else default_tm
    eff_tn = (
        block_tile[1]
        if block_tile is not None
        else (default_tn if tile_n is None else tile_n)
    )
    qo_bytes = batch * seqlen_q * heads_q * head_dim * 2
    if qo_bytes > _MHA_V4_MAX_TENSOR_BYTES:
        return False
    chunk_sk = min(seqlen_k, _mha_v4_sol_max_seqlen_k(fmt, tile_n, block_tile))
    # AITER rounds KV sequence spans up to whole tile_n multiples at launch.
    rounded_sk = ((chunk_sk + eff_tn - 1) // eff_tn) * eff_tn
    kv_bytes = batch * rounded_sk * heads_kv * head_dim * 2
    if kv_bytes > _MHA_V4_MAX_TENSOR_BYTES:
        return False
    num_q_tiles = (seqlen_q + eff_tm - 1) // eff_tm
    chunk_kv_blocks = (chunk_sk + eff_tn - 1) // eff_tn
    total_lut_entries = batch * heads_q * num_q_tiles * chunk_kv_blocks
    return total_lut_entries <= _MHA_V4_SOL_MAX_TOTAL_LUT_ENTRIES


def _mha_v4_kv_valid(k: torch.Tensor, v: torch.Tensor) -> bool:
    return (
        k.ndim == v.ndim == 4
        and k.is_cuda
        and v.is_cuda
        and k.device == v.device
        and k.dtype == v.dtype == torch.bfloat16
        and k.shape == v.shape
        and min(k.shape[:3]) > 0
        and k.shape[-1] == 128
    )


def _mha_v4_q_valid(q: torch.Tensor, batch: int, device: torch.device) -> bool:
    return (
        q.ndim == 4
        and q.is_cuda
        and q.device == device
        and q.dtype == torch.bfloat16
        and q.shape[0] == batch
        and q.shape[1] > 0
        and q.shape[2] > 0
        and q.shape[-1] == 128
    )


def _gqa_ratio_valid(q_heads: int, kv_heads: int) -> bool:
    return q_heads % kv_heads == 0 and q_heads // kv_heads in _MHA_V4_ALLOWED_GQA_RATIOS


def _mha_v4_common_gqa_inputs_valid(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    return (
        _mha_v4_kv_valid(k, v)
        and _mha_v4_q_valid(q, k.shape[0], k.device)
        and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
        and _gqa_ratio_valid(q.shape[2], k.shape[2])
    )


def mha_v4_sol_gqa_lse_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fmt: str = "bf16",
    block_tile: tuple[int, int] | None = None,
) -> bool:
    """Whether gfx950 AITER Sol-Attn can run this non-causal BSHD GQA call with LSE."""
    if _load_mha_v4_sol_helpers() is None:
        return False
    if (
        fmt not in _MHA_V4_SOL_SUPPORTED_FORMATS
        or not _mha_v4_format_supported_by_aiter(fmt)
    ):
        return False
    if not _mha_v4_common_gqa_inputs_valid(q, k, v):
        return False
    if block_tile is not None:
        if not hasattr(_MHA_V4, "mha_v4_block_tiles"):
            return False
        q_fmt, v_fmt, recipe = _mha_v4_recipe(fmt, sparse=True)
        operands = _MHA_V4.mha_v4_operands(
            q_fmt, q_fmt, v_fmt, *recipe.scale_modes, recipe.v_pack
        )
        if block_tile not in _MHA_V4.mha_v4_block_tiles(
            operands, _MHA_V4.MHA_V4_SOL_MODE
        ):
            return False
    tile_n = block_tile[1] if block_tile is not None else None
    if not _mha_v4_sol_seqlen_supported(fmt, k.shape[1], tile_n, block_tile):
        return False
    return _mha_v4_sol_launch_bytes_fit(
        q.shape[0],
        q.shape[1],
        q.shape[2],
        k.shape[1],
        k.shape[2],
        q.shape[3],
        fmt,
        tile_n,
        block_tile,
    )


def mha_v4_gqa_lse_supported(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, fmt: str = "bf16"
) -> bool:
    """Whether ``aiter.ops.mha_v4`` can run this non-causal BSHD GQA call with LSE."""
    if _MHA_V4 is None or not USE_AITER_GFX95:
        return False
    if fmt not in _MHA_V4_SUPPORTED_FORMATS or not _mha_v4_format_supported_by_aiter(
        fmt
    ):
        return False
    if not _mha_v4_common_gqa_inputs_valid(q, k, v):
        return False
    # Check logical contiguous BF16 byte sizes (strided views are compacted
    # automatically on launch when their span exceeds 4 GiB).
    return (
        q.numel() * 2 <= _MHA_V4_MAX_TENSOR_BYTES
        and k.numel() * 2 <= _MHA_V4_MAX_TENSOR_BYTES
    )


@dataclass(slots=True, kw_only=True, eq=False, repr=False)
class _MhaV4KV:
    fmt: str
    q_fmt: object
    v_fmt: object
    q_sm: object
    k_sm: object
    v_sm: object
    batch: int
    seqlen_k: int
    heads_kv: int
    k_q: torch.Tensor
    k_s: torch.Tensor
    v_q: torch.Tensor
    v_s: torch.Tensor
    k_mean: torch.Tensor | None


@dataclass(slots=True, kw_only=True, eq=False, repr=False)
class MhaV4PreparedKV(_MhaV4KV):
    """Per-forward pre-quantized K/V state reused across GQA head groups.

    Eliminates repeated ``_k_mean`` + K/V quantization across shared-KV Ulysses
    head groups (e.g. G=4 on 10s, G=2 on 2s on 8x MI355X) with zero persistent
    VRAM. Outputs are 0-ULP identical when ``k_mean == 0`` (common-mode gate
    off) and match AITER's BF16-rounded ``q @ k_mean`` LSE shift otherwise.
    """

    recipe: object


def _resolve_mha_v4_format_spec(fmt: str) -> tuple[object, object, dict[str, object]]:
    """Map canonical MHA v4 format name to ``(qk_fmt, v_fmt, scale_kwargs)``."""
    af = _MHA_V4.AttentionFormat
    sm = _MHA_V4.AttentionScaleMode
    fp8 = _MHA_V4.native_fp8_format()
    if fmt == "bf16":
        return af.BF16, af.BF16, {}
    if fmt == "fp8":
        return fp8, fp8, {}
    if fmt == "mxfp8":
        return (
            fp8,
            fp8,
            {
                "q_scale_mode": sm.E8M0_PER_1X32,
                "k_scale_mode": sm.E8M0_PER_1X32,
                "v_scale_mode": sm.F32_PER_TENSOR,
            },
        )
    if fmt == "bf16fp8":
        return af.BF16, fp8, {}
    if fmt == "i8fp8":
        return af.INT8, fp8, {}
    if fmt == "mxfp6":
        return af.MXFP6, fp8, {}
    if fmt == "mxfp6_all":
        return af.MXFP6, af.MXFP6, {}
    if fmt == "f6f4":
        return af.MXFP6, af.MXFP4, {}
    if fmt == "mxfp4":
        return af.MXFP4, af.MXFP4, {}
    raise ValueError(f"Unsupported MHA v4 format {fmt!r}")


_MHA_V4_MX6_FORMATS = ("mxfp6", "mxfp6_all", "f6f4")
_MHA_V4_MX_PACKED_FORMATS = ("mxfp6", "mxfp6_all", "f6f4", "mxfp4")


def _mha_v4_recipe(fmt: str, *, sparse: bool):
    q_fmt, v_fmt, scale_kwargs = _resolve_mha_v4_format_spec(fmt)
    recipe = _MHA_V4._resolve_raw_recipe(
        q_fmt,
        q_fmt,
        v_fmt,
        scale_kwargs.get("q_scale_mode"),
        scale_kwargs.get("k_scale_mode"),
        scale_kwargs.get("v_scale_mode"),
        sparse=sparse,
    )
    return q_fmt, v_fmt, recipe


def _mha_v4_quantize_kv(k, v, fmt, recipe, *, sparse: bool):
    if fmt == "bf16":
        return k, k, v, v, None
    k_mean = None if fmt == "bf16fp8" else _MHA_V4._k_mean(k, recipe.kind)
    if fmt == "mxfp4":
        raw, k_s = _MHA_V4.quantize_mxfp4_k(k, k_mean)
        k_q = _MHA_V4.mxfp4_k_view(raw, k_s)
        v_raw, v_s = _MHA_V4.quantize_v_mxfp4_fp6_p(v)
        v_q = _MHA_V4.mxfp4_v_view(v_raw, v_s, k.shape[1])
        return k_q, k_s, v_q, v_s, k_mean
    if fmt in _MHA_V4_MX6_FORMATS:
        # Dense consumes raw packed tensors. Sol-Attn needs the logical views.
        if sparse:
            raw, scale = _MHA_V4.quantize_mxfp6_k(k, k_mean)
            k_q, k_s = _MHA_V4.mxfp6_k_view(raw, scale, *k.shape[:3])
        else:
            _, quant_k6, _ = _MHA_V4.mha_v4_mx_producers(
                _MHA_V4.AttentionFormat.MXFP6, k.shape[-1]
            )
            k_q, k_s = quant_k6(k, k_mean)
        if fmt == "mxfp6":
            v_q, v_s = _MHA_V4.quantize_v_fp8(v)
        elif fmt == "mxfp6_all":
            v_q, v_s = _MHA_V4.quantize_v_mxfp6_fp6_p(v)
        else:
            v_q, v_s = _MHA_V4.quantize_v_mxfp4_fp6_p(v)
            if sparse:
                v_q = _MHA_V4.mxfp4_v_view(v_q, v_s, k.shape[1])
        return k_q, k_s, v_q, v_s, k_mean

    if fmt == "mxfp8" and not sparse:
        v_q, v_s = _MHA_V4.quantize_fp8(v)
        k_q, k_s = _MHA_V4.quantize_mxfp8_k(k, k_mean)
        return k_q, k_s, v_q, v_s, k_mean
    if fmt == "bf16fp8":
        k_q, k_s = k, k
    elif fmt == "fp8":
        k_q, k_s = _MHA_V4.quantize_fp8_rotated(k, k_mean)
    elif fmt == "mxfp8":
        k_q, k_s = _MHA_V4.quantize_mxfp8_k(k, k_mean)
    elif fmt == "i8fp8":
        k_adj = (
            (k.float() - k_mean.unsqueeze(1)).to(k.dtype) if k_mean is not None else k
        )
        k_q, k_s = _MHA_V4.quantize_int8(k_adj)
    else:
        raise ValueError(f"Unsupported MHA v4 format {fmt!r}")
    v_q, v_s = _MHA_V4.quantize_fp8(v)
    return k_q, k_s, v_q, v_s, k_mean


def _mha_v4_checked_q(q: torch.Tensor, prepared: _MhaV4KV):
    q_c = q.contiguous()
    if not _mha_v4_q_valid(q_c, prepared.batch, prepared.k_q.device):
        raise ValueError(
            f"Expected BF16 GPU 4D BSHD q with batch={prepared.batch} and "
            f"head_dim=128 on {prepared.k_q.device}, got shape={tuple(q_c.shape)} "
            f"dtype={q_c.dtype} device={q_c.device}"
        )
    if not _gqa_ratio_valid(q_c.shape[2], prepared.heads_kv):
        raise ValueError(
            f"q heads ({q_c.shape[2]}) / prepared kv heads ({prepared.heads_kv}) "
            f"must be an exact power-of-two ratio in {sorted(_MHA_V4_ALLOWED_GQA_RATIOS)}"
        )
    return q_c


def _mha_v4_quantize_q(q, fmt, softmax_scale, *, sparse: bool):
    if fmt in ("bf16", "bf16fp8"):
        return q, q
    if fmt == "fp8":
        return _MHA_V4.quantize_fp8_rotated(q)
    if fmt == "i8fp8":
        return _MHA_V4.quantize_int8(q)
    if fmt == "mxfp8":
        return _MHA_V4.quantize_mxfp8_q(q, _MHA_V4.mha_v4_q_multiplier(softmax_scale))
    if fmt == "mxfp4":
        return _MHA_V4.quantize_mxfp4_q(q, _MHA_V4.mha_v4_q_multiplier(softmax_scale))
    if fmt in _MHA_V4_MX6_FORMATS:
        mult = _MHA_V4.mha_v4_q_multiplier(softmax_scale)
        if sparse:
            return _MHA_V4.quantize_mxfp6_q(q, mult)
        quant_q6, _, _ = _MHA_V4.mha_v4_mx_producers(
            _MHA_V4.AttentionFormat.MXFP6, q.shape[-1]
        )
        return quant_q6(q, mult)
    raise ValueError(f"Unsupported prepared MHA v4 format {fmt!r}")


@torch.compiler.disable
def mha_v4_prepare_kv(
    k: torch.Tensor, v: torch.Tensor, *, fmt: str
) -> MhaV4PreparedKV | None:
    """Pre-quantize K and V once for reuse across GQA Q-head groups."""
    if (
        _MHA_V4 is None
        or fmt == "bf16"
        or fmt not in _MHA_V4_SUPPORTED_FORMATS
        or not _mha_v4_format_supported_by_aiter(fmt)
    ):
        return None
    if not _mha_v4_kv_valid(k, v):
        return None
    k_c = k.contiguous()
    v_c = v.contiguous()
    q_fmt, v_fmt, recipe = _mha_v4_recipe(fmt, sparse=False)
    q_sm, k_sm, v_sm = recipe.scale_modes
    k_q, k_s, v_q, v_s, k_mean = _mha_v4_quantize_kv(
        k_c, v_c, fmt, recipe, sparse=False
    )
    return MhaV4PreparedKV(
        fmt=fmt,
        recipe=recipe,
        k_q=k_q,
        k_s=k_s,
        v_q=v_q,
        v_s=v_s,
        k_mean=k_mean,
        batch=k_c.shape[0],
        seqlen_k=k_c.shape[1],
        heads_kv=k_c.shape[2],
        q_fmt=q_fmt,
        v_fmt=v_fmt,
        q_sm=q_sm,
        k_sm=k_sm,
        v_sm=v_sm,
    )


@torch.compiler.disable
def mha_v4_forward_with_prepared_kv(
    q: torch.Tensor,
    prepared: MhaV4PreparedKV,
    softmax_scale: float,
    *,
    restore_k_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run gfx950 MHA v4 from pre-quantized ``prepared`` K/V.

    Returns ``(out, lse, pending_k_mean)``. When ``restore_k_mean=False``,
    ``pending_k_mean`` is returned unapplied so the caller can fuse the
    ``(q @ k_mean) * softmax_scale`` LSE shift (and zero-skip it on GPU when
    ``k_mean == 0``) directly into ``apply_attention_sink_and_pad``.
    """
    q_c = _mha_v4_checked_q(q, prepared)
    fmt = prepared.fmt
    if fmt == "bf16":
        raise ValueError(f"Unsupported prepared MHA v4 format {fmt!r}")
    q_q, q_s = _mha_v4_quantize_q(q_c, fmt, softmax_scale, sparse=False)
    if fmt in _MHA_V4_MX6_FORMATS:
        out = torch.empty_like(q_c)
        lse = _MHA_V4._empty_lse(q_c, True)
        _MHA_V4._launch_mxfp6(
            q_q,
            q_s,
            prepared.k_q,
            prepared.k_s,
            prepared.v_q,
            prepared.v_s,
            out,
            prepared.seqlen_k,
            prepared.heads_kv,
            int(prepared.v_fmt),
            int(prepared.recipe.v_pack),
            softmax_scale,
            None,
            lse,
        )
    else:
        out, lse = _MHA_V4.mha_v4_packed(
            q_q,
            prepared.k_q,
            prepared.v_q,
            q_s,
            prepared.k_s,
            prepared.v_s,
            prepared.q_fmt,
            prepared.q_fmt,
            prepared.v_fmt,
            prepared.q_sm,
            prepared.k_sm,
            prepared.v_sm,
            softmax_scale=softmax_scale,
            return_lse=True,
            v_pack=prepared.recipe.v_pack,
        )

    if restore_k_mean:
        lse = _MHA_V4._restore_k_mean_in_lse(lse, q_c, prepared.k_mean, softmax_scale)
        return out, lse, None
    return out, lse, prepared.k_mean


@dataclass(slots=True, kw_only=True, eq=False, repr=False)
class MhaV4SolPreparedKV(_MhaV4KV):
    """Per-forward pre-quantized and pre-pooled K/V state for gfx950 Sol-Attn.

    Quantizes K/V and computes the pooled ``mean_k`` / ``mean_v`` branch once
    per layer per rank and reuses them across all shared-KV Ulysses Q-head
    groups (e.g. G=4 on 10s, G=2 on 2s on 8x MI355X) with zero persistent VRAM.
    Matches AITER ``sol_prepare`` + ``mha_v4_packed`` bit-for-bit across tested
    gfx950 recipes when paired with identical ``beta`` and ``force_block_mask``.
    """

    v_pack: object
    tile_m: int
    tile_n: int
    mean_k: torch.Tensor
    mean_k_scale: torch.Tensor | None
    k_routing: torch.Tensor
    mean_v: torch.Tensor
    mean_v_scale: torch.Tensor | None


def _sol_attn_block_mean_zero_sync(xf: torch.Tensor, block_n: int) -> torch.Tensor:
    """Zero-sync, 0-ULP equivalent of AITER ``_sol_attn_block_mean``.

    Upstream ``counts[-1] = block_n - pad`` causes an implicit CPU->GPU
    synchronizing copy whenever ``seqlen_k % block_n != 0`` (including MAGI-2
    2s=46,936 and 10s=227,280). Building ``counts`` on-device with
    ``torch.where`` avoids the sync while producing identical float32 outputs.
    """
    batch, seqlen_k, nhead_kv, channels = xf.shape
    num_kv_blocks = (seqlen_k + block_n - 1) // block_n
    pad = num_kv_blocks * block_n - seqlen_k
    if pad:
        idx = torch.arange(num_kv_blocks, device=xf.device)
        counts = torch.where(
            idx == (num_kv_blocks - 1),
            float(block_n - pad),
            float(block_n),
        ).to(torch.float32)
        xf = torch.nn.functional.pad(xf, (0, 0, 0, 0, 0, pad))
    else:
        counts = torch.full(
            (num_kv_blocks,), float(block_n), dtype=torch.float32, device=xf.device
        )
    xf = xf.reshape(batch, num_kv_blocks, block_n, nhead_kv, channels)
    return xf.sum(dim=2) / counts.view(1, num_kv_blocks, 1, 1)


def _sol_attn_pool_reuse_descale_zero_sync(
    sol_mod, x_quant: torch.Tensor, block_n: int
) -> torch.Tensor:
    """Zero-sync equivalent of AITER ``_sol_attn_pool_reuse_descale``."""
    if sol_mod._sol_attn_pool_kernel_ok(x_quant):
        return sol_mod._sol_attn_pool_reuse_descale(x_quant, block_n)
    mean = _sol_attn_block_mean_zero_sync(x_quant.float(), block_n)
    if not x_quant.dtype.is_floating_point:
        mean = mean.round()
    return mean.to(x_quant.dtype).contiguous()


@torch.compiler.disable
def mha_v4_sol_prepare_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    fmt: str = "bf16",
    block_tile: tuple[int, int] | None = None,
) -> MhaV4SolPreparedKV | None:
    """Quantize and pool K/V once for reuse across Sol-Attn GQA Q-head groups."""
    sol_mod = _load_mha_v4_sol_helpers()
    if (
        sol_mod is None
        or fmt not in _MHA_V4_SOL_SUPPORTED_FORMATS
        or not _mha_v4_format_supported_by_aiter(fmt)
    ):
        return None
    if not _mha_v4_kv_valid(k, v) or not _mha_v4_sol_seqlen_supported(
        fmt, k.shape[1], block_tile[1] if block_tile else None, block_tile
    ):
        return None
    k_c = k.contiguous()
    v_c = v.contiguous()
    q_fmt, v_fmt, recipe = _mha_v4_recipe(fmt, sparse=True)
    q_sm, k_sm, v_sm = recipe.scale_modes
    v_pack = recipe.v_pack
    operands = _MHA_V4.mha_v4_operands(q_fmt, q_fmt, v_fmt, q_sm, k_sm, v_sm, v_pack)
    if block_tile is not None:
        if not hasattr(_MHA_V4, "mha_v4_block_tiles"):
            return None
        if block_tile not in _MHA_V4.mha_v4_block_tiles(
            operands, _MHA_V4.MHA_V4_SOL_MODE
        ):
            return None
    tile_m, tile_n = (
        _MHA_V4.mha_v4_block_tile(operands, _MHA_V4.MHA_V4_SOL_MODE)
        if block_tile is None
        else block_tile
    )
    if not _mha_v4_sol_seqlen_supported(fmt, k_c.shape[1], tile_n, (tile_m, tile_n)):
        return None
    if not _mha_v4_sol_launch_bytes_fit(
        k_c.shape[0],
        1,
        1,
        k_c.shape[1],
        k_c.shape[2],
        k_c.shape[3],
        fmt,
        tile_n,
        (tile_m, tile_n),
    ):
        return None

    k_q, k_s, v_q, v_s, k_mean = _mha_v4_quantize_kv(k_c, v_c, fmt, recipe, sparse=True)
    if fmt == "mxfp6":
        v_pack = _MHA_V4.AttentionPack.DEFAULT
    mean_k_scale: torch.Tensor | None = None
    mean_v_scale: torch.Tensor | None = None
    if fmt in _MHA_V4_MX_PACKED_FORMATS:
        pooled_k = _sol_attn_pool_bf16(k_c, tile_n, shift=k_mean)
        k_packed_fmt = "mxfp4" if fmt == "mxfp4" else "mxfp6"
        mean_k, mean_k_scale = sol_mod._sol_attn_pack_k(pooled_k, k_packed_fmt, tile_n)
        k_routing = pooled_k
    elif fmt != "mxfp8":
        mean_k = _sol_attn_pool_reuse_descale_zero_sync(sol_mod, k_q, tile_n)
        k_routing = mean_k
    else:
        pooled_k = _sol_attn_pool_e8m0(sol_mod, k_q, k_s, tile_n)
        mean_k, raw_ks = sol_mod._e8m0_quantize(pooled_k, k_q.dtype)
        mean_k_scale = sol_mod._sol_attn_pad_scale_rows(raw_ks)
        k_routing = sol_mod._e8m0_dequantize(mean_k, raw_ks)

    if fmt in ("mxfp6_all", "f6f4", "mxfp4"):
        pooled_v = _sol_attn_pool_bf16(v_c, tile_n)
        blocks_v = pooled_v.shape[1]
        padded_v = sol_mod._sol_attn_pad_to_tile(pooled_v, tile_n)
        if fmt in ("f6f4", "mxfp4"):
            raw_mv, mean_v_scale = _MHA_V4.quantize_v_mxfp4_fp6_p(padded_v)
            mean_v = _MHA_V4.mxfp4_v_view(raw_mv, mean_v_scale, blocks_v)
        else:
            view_mv, mean_v_scale = _MHA_V4.quantize_v_mxfp6_fp6_p(padded_v)
            mean_v = view_mv[:, :blocks_v]
    else:
        mean_v = _sol_attn_pool_reuse_descale_zero_sync(sol_mod, v_q, tile_n)

    return MhaV4SolPreparedKV(
        fmt=fmt,
        q_fmt=q_fmt,
        v_fmt=v_fmt,
        q_sm=q_sm,
        k_sm=k_sm,
        v_sm=v_sm,
        v_pack=v_pack,
        tile_m=tile_m,
        tile_n=tile_n,
        batch=k_c.shape[0],
        seqlen_k=k_c.shape[1],
        heads_kv=k_c.shape[2],
        k_q=k_q,
        k_s=k_s,
        v_q=v_q,
        v_s=v_s,
        k_mean=k_mean,
        mean_k=mean_k,
        mean_k_scale=mean_k_scale,
        k_routing=k_routing,
        mean_v=mean_v,
        mean_v_scale=mean_v_scale,
    )


@torch.compiler.disable
def mha_v4_sol_forward_with_prepared_kv(
    q: torch.Tensor,
    prepared: MhaV4SolPreparedKV,
    softmax_scale: float,
    *,
    beta: float,
    force_block_mask: torch.Tensor | None = None,
    restore_k_mean: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Run gfx950 Sol-Attn from pre-quantized & pre-pooled ``prepared`` K/V.

    Returns ``(out, lse, pending_k_mean)``. When ``restore_k_mean=False``,
    ``pending_k_mean`` is returned unapplied so ``apply_attention_sink_and_pad``
    can fuse the ``(q @ k_mean) * softmax_scale`` shift directly into sink scaling.
    """
    if not math.isfinite(beta):
        raise ValueError(f"Sol-Attn beta must be finite, got {beta!r}")
    sol_mod = _load_mha_v4_sol_helpers()
    if sol_mod is None:
        raise RuntimeError("aiter.ops.mha_v4 Sol-Attn is not available on this device")

    q_c = _mha_v4_checked_q(q, prepared)
    tile_m, tile_n = prepared.tile_m, prepared.tile_n
    fmt = prepared.fmt
    if not _mha_v4_sol_launch_bytes_fit(
        q_c.shape[0],
        q_c.shape[1],
        q_c.shape[2],
        prepared.seqlen_k,
        prepared.heads_kv,
        q_c.shape[3],
        fmt,
        tile_n,
        (tile_m, tile_n),
    ):
        raise ValueError(
            f"Sol-Attn operands exceed AITER's 4 GiB addressing limit "
            f"(q={tuple(q_c.shape)}, seqlen_k={prepared.seqlen_k}, heads_kv={prepared.heads_kv})"
        )
    q_q, q_s = _mha_v4_quantize_q(q_c, fmt, softmax_scale, sparse=True)
    if fmt == "mxfp8":
        q_pooled = _sol_attn_pool_e8m0(sol_mod, q_q, q_s, tile_m)
    else:
        q_routing = q_c if fmt in _MHA_V4_MX_PACKED_FORMATS else q_q
        q_pooled = sol_mod._sol_attn_pool_q(q_routing, tile_m)
        del q_routing

    seqlen_k = prepared.seqlen_k
    num_kv_blocks = (seqlen_k + tile_n - 1) // tile_n
    partial_tail = (seqlen_k % tile_n) != 0

    batch, seqlen_q, nhead_q, _ = q_c.shape
    num_q_tiles = (seqlen_q + tile_m - 1) // tile_m

    block_attn_mask = sol_mod._sol_attn_route(
        q_pooled,
        prepared.k_routing,
        beta,
        partial_tail=partial_tail,
    )
    del q_pooled
    if force_block_mask is not None:
        if force_block_mask.dtype != torch.bool:
            raise ValueError(
                f"force_block_mask must be bool, got {force_block_mask.dtype}"
            )
        if force_block_mask.device != q_c.device:
            raise ValueError(
                f"force_block_mask device ({force_block_mask.device}) must match "
                f"q device ({q_c.device})"
            )
        if force_block_mask.ndim not in (2, 3, 4):
            raise ValueError(
                f"force_block_mask must be 2D/3D/4D ([B, Hq, M, N] broadcastable; "
                f"3D is [Hq, M, N]), got shape {tuple(force_block_mask.shape)}"
            )
        target_shape = (batch, nhead_q, num_q_tiles, num_kv_blocks)
        padded_mask_shape = (1,) * (4 - force_block_mask.ndim) + tuple(
            force_block_mask.shape
        )
        if any(
            m not in (1, t)
            for m, t in zip(padded_mask_shape, target_shape, strict=True)
        ):
            raise ValueError(
                f"force_block_mask shape {tuple(force_block_mask.shape)} is not "
                f"broadcast-compatible with {target_shape}"
            )
        block_attn_mask = block_attn_mask | force_block_mask

    num_work_items = batch * nhead_q * num_q_tiles
    max_kv_blocks = _mha_v4_sol_max_kv_blocks(fmt, (tile_m, tile_n))
    if num_kv_blocks <= max_kv_blocks:
        kv_block_indices, lut_start, lut_count = sol_mod.block_attn_mask_to_ragged_lut(
            block_attn_mask
        )
        lut_start = lut_start.to(torch.int32)
        lut_count = lut_count.to(torch.int32)
        block_bitmap = _pack_sol_block_bitmap(
            block_attn_mask,
            num_work_items=num_work_items,
            num_kv_blocks=num_kv_blocks,
            tile_n=tile_n,
        )
        del block_attn_mask

        out, lse = _MHA_V4.mha_v4_packed(
            q_q,
            prepared.k_q,
            prepared.v_q,
            q_s,
            prepared.k_s,
            prepared.v_s,
            prepared.q_fmt,
            prepared.q_fmt,
            prepared.v_fmt,
            prepared.q_sm,
            prepared.k_sm,
            prepared.v_sm,
            softmax_scale=softmax_scale,
            return_lse=True,
            kv_block_indices=kv_block_indices,
            lut_start=lut_start,
            lut_count=lut_count,
            mean_k=prepared.mean_k,
            mean_v=prepared.mean_v,
            block_bitmap=block_bitmap,
            mean_k_scale=prepared.mean_k_scale,
            mean_v_scale=prepared.mean_v_scale,
            block_tile=(tile_m, tile_n),
            v_pack=prepared.v_pack,
        )
    else:
        if fmt not in _MHA_V4_SOL_KV_SPLIT_FORMATS:
            raise ValueError(
                f"Sol-Attn format {fmt!r} exceeds LUT block cap "
                f"({num_kv_blocks} > {max_kv_blocks}) without KV-split support"
            )
        # Partition globally-routed KV blocks across balanced chunks <= max_kv_blocks
        # (e.g. 30s BF16: 10,596 blocks -> 2x5,298 <= 8,192) and merge exact via LSE.
        # Preallocate the stacked partial buffers so AITER writes directly into each
        # slice without duplicating partial outputs via torch.stack.
        n_chunks = (num_kv_blocks + max_kv_blocks - 1) // max_kv_blocks
        chunk_blocks = (num_kv_blocks + n_chunks - 1) // n_chunks
        stacked_o = torch.empty(
            (n_chunks, batch, seqlen_q, nhead_q, 128),
            dtype=q_c.dtype,
            device=q_c.device,
        )
        stacked_lse = torch.empty(
            (n_chunks, batch, nhead_q, seqlen_q),
            dtype=torch.float32,
            device=q_c.device,
        )
        for ci in range(n_chunks):
            b0 = ci * chunk_blocks
            b1 = min(b0 + chunk_blocks, num_kv_blocks)
            t0 = b0 * tile_n
            t1 = min(b1 * tile_n, seqlen_k)
            m_c = block_attn_mask[..., b0:b1].contiguous()
            kv_idx, ls, lc = sol_mod.block_attn_mask_to_ragged_lut(m_c)
            bmp = _pack_sol_block_bitmap(
                m_c,
                num_work_items=num_work_items,
                num_kv_blocks=b1 - b0,
                tile_n=tile_n,
            )
            del m_c
            k_c = prepared.k_q[:, t0:t1].contiguous()
            v_c = prepared.v_q[:, t0:t1].contiguous()
            ks_c = k_c if fmt in ("bf16", "bf16fp8") else prepared.k_s
            vs_c = v_c if fmt == "bf16" else prepared.v_s
            mk_c = prepared.mean_k[:, b0:b1].contiguous()
            mv_c = prepared.mean_v[:, b0:b1].contiguous()
            _MHA_V4.mha_v4_packed(
                q_q,
                k_c,
                v_c,
                q_s,
                ks_c,
                vs_c,
                prepared.q_fmt,
                prepared.q_fmt,
                prepared.v_fmt,
                prepared.q_sm,
                prepared.k_sm,
                prepared.v_sm,
                softmax_scale=softmax_scale,
                out=stacked_o[ci],
                lse=stacked_lse[ci],
                return_lse=True,
                kv_block_indices=kv_idx,
                lut_start=ls.to(torch.int32),
                lut_count=lc.to(torch.int32),
                mean_k=mk_c,
                mean_v=mv_c,
                block_bitmap=bmp,
                mean_k_scale=prepared.mean_k_scale,
                mean_v_scale=prepared.mean_v_scale,
                block_tile=(tile_m, tile_n),
                v_pack=prepared.v_pack,
            )
        del block_attn_mask
        out = torch.empty_like(q_c)
        lse = torch.empty(
            (batch, nhead_q, seqlen_q), dtype=torch.float32, device=q_c.device
        )
        for bi in range(batch):
            _lse_merge(stacked_o[:, bi], stacked_lse[:, bi], out[bi], lse_out=lse[bi])
        del stacked_o, stacked_lse

    if restore_k_mean and prepared.k_mean is not None:
        lse = _MHA_V4._restore_k_mean_in_lse(lse, q_c, prepared.k_mean, softmax_scale)
        return out, lse, None
    return out, lse, prepared.k_mean


@torch.compiler.disable
def mha_v4_sol_attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    *,
    fmt: str = "f6f4",
    beta: float = 1.35,
    block_tile: tuple[int, int] | None = None,
    force_block_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-call gfx950 AITER Sol-Attn returning ``(out, lse)`` or ``None``.

    Shares the fast zero-sync BF16/E8M0 pooling, bitmap packing, KV-split, and
    ``k_mean`` LSE restoration pipeline with ``MhaV4SolPreparedKV``.
    """
    if not mha_v4_sol_gqa_lse_supported(q, k, v, fmt=fmt, block_tile=block_tile):
        return None
    prepared = mha_v4_sol_prepare_kv(k, v, fmt=fmt, block_tile=block_tile)
    if prepared is None:
        return None
    out, lse, _ = mha_v4_sol_forward_with_prepared_kv(
        q,
        prepared,
        softmax_scale,
        beta=beta,
        force_block_mask=force_block_mask,
        restore_k_mean=True,
    )
    return out, lse


@torch.compiler.disable
def mha_v4_forward_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    fmt: str = "bf16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run non-causal gfx950 MHA v4 (GQA 1..16:1, head_dim=128) returning ``(out, lse)``.

    ``fmt="bf16"`` calls ``mha_v4_packed`` directly so strided packed-QKV views
    need zero contiguous copies, and splits an under-occupied final CU wave
    across key ranges merged by LSE (``_mha_v4_bf16_split_plan``) when that
    improves gfx950 CU utilization. Quantized formats (``mxfp8``, ``fp8``,
    ``bf16fp8``, ``i8fp8``, ``mxfp6``, ``mxfp6_all``, ``f6f4``, ``mxfp4``) run ``mha_v4``
    on contiguous BSHD views and return the ``[B, H, S]`` FP32 softmax LSE for
    exact sink rescaling.
    """
    if _MHA_V4 is None:
        raise RuntimeError("aiter.ops.mha_v4 is not available on this device")
    if fmt == "bf16":
        if _mha_v4_tensor_byte_span(q) > _MHA_V4_MAX_TENSOR_BYTES:
            q = q.contiguous()
        if _mha_v4_tensor_byte_span(k) > _MHA_V4_MAX_TENSOR_BYTES:
            k = k.contiguous()
        if _mha_v4_tensor_byte_span(v) > _MHA_V4_MAX_TENSOR_BYTES:
            v = v.contiguous()
        if q.shape[0] == 1:
            plan = _mha_v4_bf16_split_plan(
                q.shape[1], k.shape[1], q.shape[2], q.shape[3], q.device
            )
            if plan is not None:
                return _mha_v4_bf16_split_with_lse(
                    q, k, v, softmax_scale, plan[0], plan[1]
                )
        return tuple(_mha_v4_bf16_packed(q, k, v, softmax_scale, return_lse=True))

    qk_fmt, v_fmt, scale_kwargs = _resolve_mha_v4_format_spec(fmt)

    result = _MHA_V4.mha_v4(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        qk_fmt,
        qk_fmt,
        v_fmt,
        softmax_scale=softmax_scale,
        return_lse=True,
        **scale_kwargs,
    )
    return tuple(result)


# fmha v3 and MHA v4 run one 256-row query tile per CU per wave. When the last
# wave holds only a few tiles (Pika H3 Flex 5 s on 8 GPUs: 7 heads x 148 tiles
# = 4 waves + 12 tiles on 256 CUs; MAGI-2 2 s G=2 on 8 MI355X: 4 heads x 152
# tiles = 2 waves + 96 tiles on 256 CUs), the tail rows finish sooner with their
# keys split over every CU and the partial results merged by LSE. Adapted from
# tail_plan in github.com/Pika-Labs/Pika-H3-Flex, branch contrib/amd-mi350x
# (src/pika_h3/sp_model.py, Apache-2.0).
_TILE_ROWS = 256
# that branch reports no gain at 8+ waves: a nearly idle last wave runs at a
# higher clock under the power cap
_TAIL_MAX_WAVES = 6
_MHA_V4_TAIL_MIN_CHUNK_KEYS = 512
_MHA_V4_FULL_SPLIT_MIN_KEYS = 2048
_MHA_V4_MAX_KEY_CHUNKS = 16
_LSE_MERGE_BLOCK_R = 16


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=1)
def _mha_v4_bf16_supports_seqlens_k() -> bool:
    if _MHA_V4 is None:
        return False
    bf16 = _MHA_V4.AttentionFormat.BF16
    varlen_capable = getattr(_MHA_V4, "_varlen_capable", None)
    if callable(varlen_capable):
        return bool(varlen_capable(bf16, bf16))
    return "seqlens_k" in inspect.signature(_MHA_V4.mha_v4_packed).parameters


@functools.lru_cache(maxsize=128)
def _mha_v4_key_range_lengths(
    splits: int, key_length: int, device: torch.device
) -> torch.Tensor | None:
    """Cached per-split ``seqlens_k`` tensor when ``splits`` does not divide ``key_length``."""
    step = key_length // splits
    if key_length == step * splits:
        return None
    lengths = torch.full((splits,), step, dtype=torch.int32, device=device)
    lengths[splits - 1] = key_length - (splits - 1) * step
    return lengths


def _mha_v4_bf16_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    *,
    out: torch.Tensor | None = None,
    seqlens_k: torch.Tensor | None = None,
    return_lse: bool = True,
):
    bf16 = _MHA_V4.AttentionFormat.BF16
    none = _MHA_V4.AttentionScaleMode.NONE
    kwargs: dict[str, object] = {
        "softmax_scale": softmax_scale,
        "out": out,
        "return_lse": return_lse,
    }
    if seqlens_k is not None:
        kwargs["seqlens_k"] = seqlens_k
    # The descale operands are unused for BF16; aiter accepts any tensor there.
    return _MHA_V4.mha_v4_packed(
        q, k, v, q, k, v, bf16, bf16, bf16, none, none, none, **kwargs
    )


def _mha_v4_bf16_split_plan(
    seqlen_q: int,
    seqlen_k: int,
    heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[int, int] | None:
    """Return ``(full_rows, chunks)`` when splitting an under-occupied final wave
    across key ranges improves gfx950 MHA v4 BF16 CU utilization, else ``None``.

    Empirical MI355X (256-CU) crossover: when ``0 <= waves <= 6`` and the tail
    wave fills at most half the CUs (``tail_tiles <= cus // 2``), splitting the
    tail wave's keys into ``chunks`` ranges consistently wins by +2.2% to +30.4%
    (e.g. MAGI-2 2 s G=2 ``S=38,671/38,672, H_q=4`` -> 2 waves + 96 tiles,
    ``chunks=8``; 2 s G=4 ``H_q=2`` -> 1 wave + 48 tiles, ``chunks=5``) while
    leaving well-filled shapes (e.g. 10 s G=4 ``S=227,280, H_q=2`` -> 6 waves +
    240 tiles) untouched on a single launch.
    """
    if (
        seqlen_q <= 0
        or seqlen_k < 2 * _MHA_V4_TAIL_MIN_CHUNK_KEYS
        or heads <= 0
        or head_dim <= 0
        or (head_dim & (head_dim - 1)) != 0
    ):
        return None
    cus = _num_cus(device.index)
    if cus <= 0:
        return None
    total_tiles = heads * -(-seqlen_q // _TILE_ROWS)
    waves, rem = divmod(total_tiles, cus)
    if rem == 0 or waves > _TAIL_MAX_WAVES:
        return None
    max_tail_tiles = cus // 2
    if waves == 0:
        if seqlen_k < _MHA_V4_FULL_SPLIT_MIN_KEYS or rem > max_tail_tiles:
            return None
        full_rows = 0
        tail_tiles = rem
    else:
        full_rows = (waves * cus // heads) * _TILE_ROWS
        if not 0 < full_rows < seqlen_q:
            return None
        tail_tiles = heads * -(-(seqlen_q - full_rows) // _TILE_ROWS)
        if tail_tiles <= 0 or tail_tiles > max_tail_tiles:
            return None

    cap = min(_MHA_V4_MAX_KEY_CHUNKS, seqlen_k // _MHA_V4_TAIL_MIN_CHUNK_KEYS)
    if cap < 2:
        return None
    allow_ragged = _mha_v4_bf16_supports_seqlens_k()
    best_c = 1
    best_score = 1.0
    for c in range(2, cap + 1):
        if not allow_ragged and seqlen_k % c != 0:
            continue
        # Wave-equivalent tail cost plus a small per-chunk merge penalty.
        tail_waves = (tail_tiles * c + cus - 1) // cus
        score = tail_waves / c + 0.003 * c
        if score < best_score:
            best_score = score
            best_c = c
    return (full_rows, best_c) if best_c >= 2 else None


def _mha_v4_bf16_split_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    full_rows: int,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run BF16 MHA v4 on ``[1, S_q, H_q, D]`` with the final partial wave split
    across ``chunks`` key ranges and fused LSE merge returning ``(out, lse)``."""
    _, seqlen_q, heads, head_dim = q.shape
    seqlen_k = k.shape[1]
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    lse = torch.empty((1, heads, seqlen_q), dtype=torch.float32, device=q.device)

    if full_rows > 0:
        _, lse_main = _mha_v4_bf16_packed(
            q[:, :full_rows],
            k,
            v,
            softmax_scale,
            out=out[:, :full_rows],
            return_lse=True,
        )
        lse[:, :, :full_rows].copy_(lse_main)

    q_tail = q[:, full_rows:] if full_rows > 0 else q
    tail_rows = seqlen_q - full_rows
    step = seqlen_k // chunks
    span = seqlen_k - (chunks - 1) * step
    # Pure zero-copy views (even for strided packed-QKV inputs) when batch == 1.
    q_split = q_tail.expand(chunks, tail_rows, heads, head_dim)
    k_split = k.unfold(1, span, step).movedim(-1, 2).squeeze(0)
    v_split = v.unfold(1, span, step).movedim(-1, 2).squeeze(0)
    seqlens_k = _mha_v4_key_range_lengths(chunks, seqlen_k, q.device)

    p_out, p_lse = _mha_v4_bf16_packed(
        q_split,
        k_split,
        v_split,
        softmax_scale,
        seqlens_k=seqlens_k,
        return_lse=True,
    )
    _lse_merge(
        p_out,
        p_lse,
        out[0, full_rows:] if full_rows > 0 else out[0],
        lse_out=lse[0, :, full_rows:] if full_rows > 0 else lse[0],
    )
    return out, lse


@triton.jit(do_not_specialize=["rows"])
def _lse_merge_kernel(
    o_ptr,
    lse_ptr,
    out_ptr,
    lse_out_ptr,
    rows,
    n_chunks,
    o_stride_c,
    o_stride_r,
    o_stride_h,
    lse_stride_c,
    lse_stride_h,
    out_stride_r,
    out_stride_h,
    lse_out_stride_h,
    CHUNKS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    r_offs = tl.program_id(1).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < rows
    r_i64 = r_offs.to(tl.int64)

    c = tl.arange(0, CHUNKS)
    live = c < n_chunks
    lse_vals = tl.load(
        lse_ptr
        + c[:, None].to(tl.int64) * lse_stride_c
        + head * lse_stride_h
        + r_i64[None, :],
        mask=live[:, None] & r_mask[None, :],
        other=float("-inf"),
    ).to(tl.float32)
    m = tl.max(lse_vals, axis=0)
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    denom = tl.sum(tl.exp(lse_vals - m_safe[None, :]), axis=0)
    if WRITE_LSE:
        merged_lse = tl.where(m == float("-inf"), float("-inf"), m + tl.log(denom))
        tl.store(
            lse_out_ptr + head * lse_out_stride_h + r_i64,
            merged_lse,
            mask=r_mask,
        )
    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)

    d = tl.arange(0, HEAD_DIM)
    acc = tl.zeros((BLOCK_R, HEAD_DIM), dtype=tl.float32)
    lse_c_ptr = lse_ptr + head * lse_stride_h + r_i64
    o_c_ptr = o_ptr + r_i64[:, None] * o_stride_r + head * o_stride_h + d[None, :]
    for _ in range(n_chunks):
        lse_ci = tl.load(
            lse_c_ptr,
            mask=r_mask,
            other=float("-inf"),
        ).to(tl.float32)
        w_ci = tl.exp(lse_ci - m_safe) * inv_denom
        o_ci = tl.load(
            o_c_ptr,
            mask=r_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        o_ci = tl.where(w_ci[:, None] > 0.0, o_ci, 0.0)
        acc += o_ci * w_ci[:, None]
        lse_c_ptr += lse_stride_c
        o_c_ptr += o_stride_c

    tl.store(
        out_ptr + r_i64[:, None] * out_stride_r + head * out_stride_h + d[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=r_mask[:, None],
    )


def _lse_merge(
    o: torch.Tensor,
    lse: torch.Tensor,
    out: torch.Tensor,
    lse_out: torch.Tensor | None = None,
) -> None:
    """o [C, rows, H, D] partial outputs, lse [C, H, rows] -> out [rows, H, D]
    (and optionally ``lse_out`` [H, rows])."""
    chunks, rows, heads, head_dim = o.shape
    if rows == 0:
        return
    write_lse = lse_out is not None
    lse_dst = lse_out if write_lse else lse
    lse_dst_stride_h = lse_out.stride(0) if write_lse else 0
    _lse_merge_kernel[(heads, triton.cdiv(rows, _LSE_MERGE_BLOCK_R))](
        o,
        lse,
        out,
        lse_dst,
        rows,
        chunks,
        o.stride(0),
        o.stride(1),
        o.stride(2),
        lse.stride(0),
        lse.stride(1),
        out.stride(0),
        out.stride(1),
        lse_dst_stride_h,
        CHUNKS=triton.next_power_of_2(chunks),
        BLOCK_R=_LSE_MERGE_BLOCK_R,
        HEAD_DIM=head_dim,
        WRITE_LSE=write_lse,
        num_warps=4,
        enable_fp_fusion=False,
    )
