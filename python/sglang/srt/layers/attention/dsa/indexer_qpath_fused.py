"""Fused DSA indexer q-path for small M (SGLANG_OPT_INDEXER_QPATH_FUSED=1).

One Triton launch replaces three on the indexer's critical path (decode / target verify / draft extend):

    rotate_activation(query)                       fast_hadamard_transform_kernel (BF16 out)
    act_quant(query, 128, scale_fmt)               _act_quant_kernel (FP8 E4M3 + FP32 scale per row)
    weights.unsqueeze(-1) * q_scale * softmax_scale   triton_poi_fused_mul_unsqueeze_0

Bit-exact by construction for head_dim 128:
- the Hadamard runs the same radix-2 butterflies in the same stage order as the JIT kernel for 128 elements
  (16 threads x 8 elements: in-thread strides 1, 2, 4, then lane-xor 1, 2, 4, 8 = element bits 3..6), each
  stage computing lo + hi and lo - hi in FP32, then out = bf16(acc * scale);
- the quantization repeats _act_quant_kernel's FP32 ops (amax floor 1e-4, optional power-of-two scale,
  x / scale, clamp +-448, FP32 -> E4M3 on store);
- the gate product is (w * q_scale) * softmax_scale in FP32, the compiled op's order.
"""

import os

import torch
import triton
import triton.language as tl

MAX_ROWS = 16 * 64  # M (tokens) x heads handled by this path
BROKEN = False  # set if the kernel fails to build; callers fall back


def enabled() -> bool:
    return os.environ.get("SGLANG_OPT_INDEXER_QPATH_FUSED", "0").strip() not in ("", "0")


@triton.jit
def _butterfly(x, BM: tl.constexpr, D: tl.constexpr, STRIDE: tl.constexpr):
    # pairs (i, i + STRIDE) with bit log2(STRIDE) of i clear: lo + hi, lo - hi
    x4 = tl.reshape(x, [BM, D // (2 * STRIDE), 2, STRIDE])
    x4 = tl.permute(x4, [0, 1, 3, 2])
    lo, hi = tl.split(x4)
    y = tl.join(lo + hi, lo - hi)
    y = tl.permute(y, [0, 1, 3, 2])
    return tl.reshape(y, [BM, D])


@triton.jit
def _indexer_qpath_kernel(
    q_ptr,
    w_ptr,
    qfp8_ptr,
    qscale_ptr,
    wout_ptr,
    n_rows,
    had_scale,
    softmax_scale,
    D: tl.constexpr,
    BM: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, D)
    rmask = rows < n_rows
    mask = rmask[:, None]
    x = tl.load(q_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    x = _butterfly(x, BM, D, 1)
    x = _butterfly(x, BM, D, 2)
    x = _butterfly(x, BM, D, 4)
    x = _butterfly(x, BM, D, 8)
    x = _butterfly(x, BM, D, 16)
    x = _butterfly(x, BM, D, 32)
    x = _butterfly(x, BM, D, 64)
    x = (x * had_scale).to(tl.bfloat16).to(tl.float32)
    # _act_quant_kernel
    amax = tl.max(tl.abs(x), axis=1)
    amax = tl.maximum(amax, 1e-4)
    fp8_max_inv = 1.0 / 448.0
    if ROUND_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(amax * fp8_max_inv)))
    else:
        scale = amax * fp8_max_inv
    y = x / scale[:, None]
    y = tl.minimum(tl.maximum(y, -448.0), 448.0)
    tl.store(qfp8_ptr + rows[:, None] * D + cols[None, :], y, mask=mask)
    tl.store(qscale_ptr + rows, scale, mask=rmask)
    w = tl.load(w_ptr + rows, mask=rmask, other=0.0)
    tl.store(wout_ptr + rows, (w * scale) * softmax_scale, mask=rmask)


def fused_indexer_qpath(
    query: torch.Tensor,
    head_weights: torch.Tensor,
    softmax_scale: float,
    round_scale: bool,
):
    """query [M, H, 128] BF16 (pre-Hadamard), head_weights [M, H] FP32 (weights_proj(x) * H^-0.5).
    Returns q_fp8 [M, H, 128], q_scale [M, H, 1] FP32, weights [M, H, 1] FP32."""
    M, H, D = query.shape
    assert D == 128 and query.dtype == torch.bfloat16 and query.is_contiguous()
    assert head_weights.dtype == torch.float32 and head_weights.shape == (M, H)
    head_weights = head_weights.contiguous()
    q_fp8 = torch.empty_like(query, dtype=torch.float8_e4m3fn)
    q_scale = torch.empty((M, H, 1), dtype=torch.float32, device=query.device)
    weights = torch.empty((M, H, 1), dtype=torch.float32, device=query.device)
    n = M * H
    if n == 0:
        return q_fp8, q_scale, weights
    BM = 16
    _indexer_qpath_kernel[(triton.cdiv(n, BM),)](
        query,
        head_weights,
        q_fp8,
        q_scale,
        weights,
        n,
        D**-0.5,
        softmax_scale,
        D=D,
        BM=BM,
        ROUND_SCALE=round_scale,
        num_warps=4,
    )
    return q_fp8, q_scale, weights
