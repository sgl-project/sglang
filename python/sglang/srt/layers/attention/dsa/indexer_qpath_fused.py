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

from sglang.srt.presets.glm53_flash import C1

_TP4_QPATH = os.environ.get("SGLANG_OPT_DSA_TP4_QPATH", "") == "warp"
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


@triton.jit
def _hadamard_exchange(x, offset: tl.constexpr):
    # The input is a single contiguous lane vector. Flip the sign of
    # the upper half of each pair so that it computes lo - hi.
    y = tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
        constraints="=f,f,r",
        args=[x, offset],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    sign = tl.where((tl.arange(0, 32) & offset) == 0, 0, 0x80000000).to(tl.uint32)
    return y + (x.to(tl.uint32, bitcast=True) ^ sign).to(tl.float32, bitcast=True)


@triton.jit
def _indexer_qpath_warp_sm103(q_ptr, w_ptr, qfp8_ptr, qscale_ptr, wout_ptr, had_scale, softmax_scale):
    # One warp per (token, head). Each lane loads four adjacent BF16
    # channels and writes a four-byte FP8 vector. No shared-memory transpose.
    row = tl.program_id(0)
    idx = row * 128 + tl.arange(0, 128)
    x = tl.load(q_ptr + idx).to(tl.float32)
    w = tl.load(w_ptr + row)
    even, odd = tl.split(tl.reshape(x, (64, 2)))
    p, r = tl.split(tl.reshape(even + odd, (32, 2)))
    q, s = tl.split(tl.reshape(even - odd, (32, 2)))
    a, b, c, d = p + r, q + s, p - r, q - s
    for i in tl.static_range(5):
        a = _hadamard_exchange(a, 1 << i)
        b = _hadamard_exchange(b, 1 << i)
        c = _hadamard_exchange(c, 1 << i)
        d = _hadamard_exchange(d, 1 << i)
    x = tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (128,))
    x = (x * had_scale).to(tl.bfloat16).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    scale = ((bits + 0x007FFFFF) & 0x7F800000).to(tl.float32, bitcast=True)
    tl.store(qfp8_ptr + idx, tl.minimum(tl.maximum(x / scale, -448.0), 448.0))
    tl.store(qscale_ptr + row, scale)
    tl.store(wout_ptr + row, (w * scale) * softmax_scale)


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
    # Each token has 32 independent Hadamard transforms.
    # Spread them across more SMs without a reduction between warps.
    if (
        _TP4_QPATH
        and round_scale
        and H == 32 and (M == 6 if C1 else M in (6, 12, 18, 24, 30))
        and query.is_cuda
        and query.device == head_weights.device
        and query.data_ptr() % 16 == 0
        and torch.cuda.get_device_capability(query.device) == (10, 3)
    ):
        _indexer_qpath_warp_sm103[(n,)](
            query, head_weights, q_fp8, q_scale, weights, D**-0.5, softmax_scale, num_warps=1
        )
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
