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
    2.7-2.9x, bitwise identical. SM100 (NVIDIA B200) was measured with the same
    full packed stride and live Triton RMSNorm + FlashInfer reference at 24 and
    48 local heads across 1536-16896 tokens: 2.9-4.3x, bitwise identical.
    Unmeasured architectures (including SM103) stay on the conservative split
    path until measured.
    """
    arch = current_arch()
    return arch.is_sm(9, 0) or arch.is_sm(10, 0) or arch.is_sm(12, 0)


def can_use_flux2_strided_qknorm_rope(q, k, q_weight, k_weight, cache) -> bool:
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.version.hip is not None
        or not q.is_cuda
        or not _packed_qk_rope_arches_measured()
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
    )


@triton.jit
def _flux2_strided_qknorm_rope_kernel(
    q_ptr,
    k_ptr,
    qw_ptr,
    kw_ptr,
    cache_ptr,
    qo_ptr,
    ko_ptr,
    ROWS: tl.constexpr,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    CACHE_STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)[:, None]
    dims = tl.arange(0, 128)[None, :]
    if tl.program_id(1) == 0:
        x_ptr, w_ptr, y_ptr = q_ptr, qw_ptr, qo_ptr
    else:
        x_ptr, w_ptr, y_ptr = k_ptr, kw_ptr, ko_ptr
    offset = (rows // HEADS).to(tl.int64) * TOKEN_STRIDE + rows % HEADS * 128
    x = tl.load(x_ptr + offset + dims, mask=rows < ROWS, other=0.0).to(tl.float32)
    # Keep the exact arithmetic and row tiling of _rms_norm_tiled_onepass.
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / 128
    rstd = tl.math.rsqrt(mean_square + EPS)
    w = tl.load(w_ptr + dims)
    normalized = (x * rstd * w).to(y_ptr.dtype.element_ty).to(tl.float32)
    even, odd = tl.split(tl.reshape(normalized, (BLOCK_ROWS, 64, 2)))
    pos = rows // HEADS % TOKENS
    half = tl.arange(0, 64)[None, :]
    cos = tl.load(cache_ptr + pos * CACHE_STRIDE + half, mask=rows < ROWS, other=0.0)
    sin = tl.load(
        cache_ptr + pos * CACHE_STRIDE + 64 + half, mask=rows < ROWS, other=0.0
    )
    # FlashInfer rounds the sine product before the cosine multiply-add.
    # A subtraction from +0 can canonicalize signed zeros. Flip the IEEE
    # sign bit explicitly, matching FlashInfer's even-lane negation.
    negative_odd = (odd.to(tl.int32, bitcast=True) ^ -2147483648).to(
        tl.float32, bitcast=True
    )
    rotated_even = tl.fma(even, cos, negative_odd * sin)
    rotated_odd = tl.fma(odd, cos, even * sin)
    rotated = tl.reshape(tl.join(rotated_even, rotated_odd), (BLOCK_ROWS, 128))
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
    block_rows = min(16, triton.next_power_of_2(max(1, rows // 512)))
    with torch.cuda.device(q.device):
        _flux2_strided_qknorm_rope_kernel[(triton.cdiv(rows, block_rows), 2)](
            q,
            k,
            q_weight,
            k_weight,
            cos_sin_cache,
            output_q,
            output_k,
            rows,
            tokens,
            heads,
            q.stride(1),
            cos_sin_cache.stride(0),
            eps,
            BLOCK_ROWS=block_rows,
        )
    return output_q, output_k
