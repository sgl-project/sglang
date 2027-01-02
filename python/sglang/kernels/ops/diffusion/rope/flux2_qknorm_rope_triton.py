"""Packed FLUX.2 Q/K RMSNorm and interleaved RoPE with native rounding."""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


def _packed_qk_rope_arches_measured() -> bool:
    """Arches where the fused packed QK RMSNorm+RoPE has been measured.

    SM90 is the original target. SM120 (GeForce RTX 50) was measured through
    ``_flux2_single_qk_rope`` at 24 and 48 local heads with the full QKV+MLP
    packed stride, the runtime ``RMSNorm`` and FlashInfer as the live reference:
    2.7-2.9x, bitwise identical. SM103 uses a separate head-group check.
    """
    arch = current_arch()
    return arch.is_sm(9, 0) or arch.is_sm(12, 0)


def _paired_rows(q: torch.Tensor, k: torch.Tensor) -> int:
    # A warp handles a whole group of heads from one token. Small inputs use a
    # different RMSNorm reduction tree, so keep their original split dispatch.
    arch = current_arch()
    heads = q.shape[2]
    if (
        not (arch.is_sm(10, 0) or arch.is_sm(10, 3))
        or heads % 4
        or not 8192 * 128 <= q.numel() < 2**31
        or q.stride(1) % 8
        or q.data_ptr() % 16
        or k.data_ptr() % 16
    ):
        return 0
    return 8 if heads % 8 == 0 else 4


def can_use_flux2_strided_qknorm_rope(q, k, q_weight, k_weight, cache) -> bool:
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.version.hip is not None
        or not q.is_cuda
        or q.ndim != 4
        or q.shape[-1] != 128
        or q.numel() == 0
        or q.is_contiguous()
        or k.shape != q.shape
        or k.stride() != q.stride()
        or q.stride(-1) != 1
        or q.stride(-2) != 128
        or q.stride(0) != q.shape[1] * q.stride(1)
        or q.stride(1) < q.shape[-2] * 128
    ):
        return False
    if any(
        t.device != q.device or t.dtype != torch.bfloat16
        for t in (q, k, q_weight, k_weight)
    ):
        return False
    if any(t.shape != (128,) or not t.is_contiguous() for t in (q_weight, k_weight)):
        return False
    return (
        isinstance(cache, torch.Tensor)
        and cache.device == q.device
        and cache.dtype == torch.float32
        and cache.ndim == 2
        and cache.shape[0] >= q.shape[1]
        and cache.shape[1] == 128
        and cache.is_contiguous()
        and (
            _packed_qk_rope_arches_measured()
            or (
                _paired_rows(q, k) != 0
                and not any(t.is_neg() for t in (q, k, q_weight, k_weight, cache))
            )
        )
    )


def can_use_flux2_strided_qknorm_rope_qkv(q, k, v, q_weight, k_weight, cache) -> bool:
    """Whether strided ``(q, k, v)`` can fuse Q/K RMSNorm+RoPE and dense V copy
    into a single paired-warp Triton launch on Blackwell (SM100 / SM103)."""
    return (
        can_use_flux2_strided_qknorm_rope(q, k, q_weight, k_weight, cache)
        and _paired_rows(q, k) != 0
        and isinstance(v, torch.Tensor)
        and v.device == q.device
        and v.dtype == torch.bfloat16
        and v.shape == q.shape
        and v.stride() == q.stride()
        and v.data_ptr() % 16 == 0
        and not v.is_neg()
    )


@triton.jit
def _norm_rope(x, w, cos, sin, EPS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / 128
    rstd = tl.math.rsqrt(mean_square + EPS)
    normalized = (x * rstd * w).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(normalized, (BLOCK_ROWS, 64, 2)))
    # FlashInfer rounds the sine product before the cosine multiply-add.
    # A subtraction from +0 can canonicalize signed zeros. Flip the IEEE
    # sign bit explicitly, matching FlashInfer's even-lane negation.
    negative_odd = (odd.to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )
    rotated_even = tl.fma(even, cos, negative_odd * sin)
    rotated_odd = tl.fma(odd, cos, even * sin)
    return tl.reshape(tl.join(rotated_even, rotated_odd), (BLOCK_ROWS, 128))


@triton.jit
def _flux2_strided_qknorm_rope_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    qw_ptr,
    kw_ptr,
    cache_ptr,
    qo_ptr,
    ko_ptr,
    vo_ptr,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    PAIRED: tl.constexpr,
    COPY_V: tl.constexpr,
):
    pid = tl.program_id(0)
    dims = tl.arange(0, 128)[None, :]
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    if PAIRED:
        # Both operands use the same rotation. Keep it resident for the whole
        # group, and avoid per-row division and masking across token boundaries.
        tl.static_assert(HEADS % BLOCK_ROWS == 0)
        token = pid // (HEADS // BLOCK_ROWS)
        head = pid % (HEADS // BLOCK_ROWS) * BLOCK_ROWS
        start = token.to(tl.int64) * TOKEN_STRIDE + head * 128
        offsets = start + tl.arange(0, BLOCK_ROWS)[:, None] * 128 + dims
        table = cache_ptr + (token % TOKENS) * CACHE_STRIDE + tl.arange(0, 64)[None, :]
        cos = tl.load(table)
        sin = tl.load(table + 64)
        for i in tl.static_range(2):
            if i == 0:
                x_ptr, w_ptr, y_ptr = q_ptr, qw_ptr, qo_ptr
            else:
                x_ptr, w_ptr, y_ptr = k_ptr, kw_ptr, ko_ptr
            x = tl.load(x_ptr + offsets).to(tl.float32)
            rotated = _norm_rope(x, tl.load(w_ptr + dims), cos, sin, EPS, BLOCK_ROWS)
            tl.store(y_ptr + rows * 128 + dims, rotated)
        if COPY_V:
            tl.store(vo_ptr + rows * 128 + dims, tl.load(v_ptr + offsets))
        return

    if tl.program_id(1) == 0:
        x_ptr, w_ptr, y_ptr = q_ptr, qw_ptr, qo_ptr
    else:
        x_ptr, w_ptr, y_ptr = k_ptr, kw_ptr, ko_ptr
    offset = (rows // HEADS).to(tl.int64) * TOKEN_STRIDE + rows % HEADS * 128
    x = tl.load(x_ptr + offset + dims, mask=rows < ROWS, other=0.0).to(tl.float32)
    pos = rows // HEADS % TOKENS
    half = tl.arange(0, 64)[None, :]
    cos = tl.load(cache_ptr + pos * CACHE_STRIDE + half, mask=rows < ROWS, other=0.0)
    sin = tl.load(
        cache_ptr + pos * CACHE_STRIDE + 64 + half, mask=rows < ROWS, other=0.0
    )
    rotated = _norm_rope(x, tl.load(w_ptr + dims), cos, sin, EPS, BLOCK_ROWS)
    tl.store(y_ptr + rows * 128 + dims, rotated, mask=rows < ROWS)


@replay_launches
def flux2_strided_qknorm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, tokens, heads, dim = q.shape
    assert dim == 128 and k.shape == q.shape
    assert q.stride() == k.stride()
    assert q.stride(-1) == 1 and q.stride(-2) == 128
    assert q.stride(0) == tokens * q.stride(1)
    assert q.dtype == k.dtype == q_weight.dtype == k_weight.dtype == torch.bfloat16
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[1] == 128
    output_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    output_k = torch.empty_like(output_q)
    rows = batch * tokens * heads
    paired = _paired_rows(q, k)
    block_rows = paired or min(16, triton.next_power_of_2(max(1, rows // 512)))
    grid = (triton.cdiv(rows, block_rows), 1 if paired else 2)
    with torch.cuda.device(q.device):
        _flux2_strided_qknorm_rope_kernel[grid](
            q,
            k,
            q,
            q_weight,
            k_weight,
            cos_sin_cache,
            output_q,
            output_k,
            output_q,
            rows,
            tokens,
            heads,
            q.stride(1),
            cos_sin_cache.stride(0),
            eps,
            BLOCK_ROWS=block_rows,
            PAIRED=bool(paired),
            COPY_V=False,
            num_warps=1 if paired else 4,
        )
    return output_q, output_k


@replay_launches
def flux2_strided_qknorm_rope_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused strided Q/K RMSNorm+interleaved RoPE and contiguous V copy."""
    batch, tokens, heads, dim = q.shape
    assert dim == 128 and k.shape == q.shape and v.shape == q.shape
    assert q.stride() == k.stride() == v.stride()
    assert q.stride(-1) == 1 and q.stride(-2) == 128
    assert q.stride(0) == tokens * q.stride(1)
    assert (
        q.dtype == k.dtype == v.dtype == q_weight.dtype == k_weight.dtype
        and q.dtype == torch.bfloat16
    )
    assert cos_sin_cache.dtype == torch.float32 and cos_sin_cache.shape[1] == 128
    paired = _paired_rows(q, k)
    assert paired != 0, "flux2_strided_qknorm_rope_qkv requires paired SM10x launch"
    output_q = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    output_k = torch.empty_like(output_q)
    output_v = torch.empty_like(output_q)
    rows = batch * tokens * heads
    grid = (triton.cdiv(rows, paired), 1)
    with torch.cuda.device(q.device):
        _flux2_strided_qknorm_rope_kernel[grid](
            q,
            k,
            v,
            q_weight,
            k_weight,
            cos_sin_cache,
            output_q,
            output_k,
            output_v,
            rows,
            tokens,
            heads,
            q.stride(1),
            cos_sin_cache.stride(0),
            eps,
            BLOCK_ROWS=paired,
            PAIRED=True,
            COPY_V=True,
            num_warps=1,
        )
    return output_q, output_k, output_v
