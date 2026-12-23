"""Int8 KV-cache store of the int_exact recipe (quantization="int_exact").

Each new key and value row (per token and KV head) is quantized as int_exact_quant8 does
and written at its slot: int8 codes plus one fp32 scale. Coverage: head_dim a power of two;
ROCm (CUDA not yet verified).
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import int8_codes, int8_row_scale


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
    KV,
    D: tl.constexpr,
):
    """Program (token * KV + head, 0 = key / 1 = value). The cache's slot strides are its
    own: in SGLang's pool a slot's entry may hold every layer's K and V."""
    i, kv = tl.program_id(0).to(tl.int64), tl.program_id(1)
    tok, kvh = i // KV, i % KV
    rd = tl.arange(0, D)
    slot = tl.load(LOC + tok).to(tl.int64)
    if kv == 0:
        x = tl.load(K + tok * stride_k + kvh * D + rd).to(tl.float32)
    else:
        x = tl.load(V + tok * stride_v + kvh * D + rd).to(tl.float32)
    s = int8_row_scale(x)
    q = int8_codes(x, s)
    if kv == 0:
        tl.store(K8 + slot * stride_k8 + kvh * D + rd, q)
        tl.store(KS8 + slot * KV + kvh, s)
    else:
        tl.store(V8 + slot * stride_v8 + kvh * D + rd, q)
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
    """k, v [tokens, KV * D] (any float dtype, unit column stride) into k8 / v8
    [slots, KV, D] int8 and k_scale / v_scale [slots, KV] fp32 at slots loc [tokens]."""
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
            num_kv_heads,
            D=head_dim,
            enable_fp_fusion=False,
        )
