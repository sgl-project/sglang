"""KV-cache store of the int_exact recipe (quantization="int_exact").

Each new key and value row (per token and KV head) is quantized with one fp32 scale and
written at its slot. Values are int8 codes, as int_exact_quant8 makes them. Keys are 12-bit
codes in two int8 planes, code = 32 * hi + lo: with one scale per row, a few large channels
leave int8 too coarse for the others. Coverage: head_dim a power of two;
ROCm (CUDA not yet verified).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import (
    int8_codes,
    int8_row_scale,
    int_codes,
    int_row_scale,
)

_KEY_QMAX = tl.constexpr(2047.0)


@triton.jit
def _int_exact_store_kv_kernel(
    K,
    V,
    LOC,
    K8,
    KS8,
    V8,
    VS8,
    stride_k,
    stride_v,
    stride_k8,
    stride_v8,
    stride_kh,
    stride_vh,
    KV,
    D: tl.constexpr,
):
    """Program (token * KV + head, 0 = key / 1 = value). The cache's slot and head strides
    are its own: in SGLang's pool a slot's entry may hold every layer's K and V."""
    i, kv = tl.program_id(0).to(tl.int64), tl.program_id(1)
    tok, kvh = i // KV, i % KV
    rd = tl.arange(0, D)
    slot = tl.load(LOC + tok).to(tl.int64)
    if kv == 0:
        x = tl.load(K + tok * stride_k + kvh * D + rd).to(tl.float32)
    else:
        x = tl.load(V + tok * stride_v + kvh * D + rd).to(tl.float32)
    if kv == 0:
        s = int_row_scale(x, _KEY_QMAX)
        c = int_codes(x, s, _KEY_QMAX)
        hi = tl.floor((c + 16.0) / 32.0)  # [-64, 64]; lo in [-16, 15]
        row = K8 + slot * stride_k8 + kvh * stride_kh
        tl.store(row + rd, hi.to(tl.int8))
        tl.store(row + D + rd, (c - hi * 32.0).to(tl.int8))
        tl.store(KS8 + slot * KV + kvh, s)
    else:
        s = int8_row_scale(x)
        q = int8_codes(x, s)
        tl.store(V8 + slot * stride_v8 + kvh * stride_vh + rd, q)
        tl.store(VS8 + slot * KV + kvh, s)


def int_exact_store_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k8: torch.Tensor,
    k_scale: torch.Tensor,
    v8: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    """k, v [tokens, KV * D] (any float dtype, unit column stride) into k8 [slots, KV, 2 D]
    (hi plane, then lo) and v8 [slots, KV, D] int8, and k_scale / v_scale [slots, KV] fp32,
    at slots loc [tokens]."""
    n = k.shape[0]
    if n:
        _int_exact_store_kv_kernel[(n * num_kv_heads, 2)](
            k,
            v,
            loc,
            k8,
            k_scale,
            v8,
            v_scale,
            k.stride(0),
            v.stride(0),
            k8.stride(0),
            v8.stride(0),
            k8.stride(1),
            v8.stride(1),
            num_kv_heads,
            D=head_dim,
            enable_fp_fusion=False,
        )
