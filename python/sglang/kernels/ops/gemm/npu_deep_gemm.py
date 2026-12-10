"""DeepGEMM-Ascend GEMMs for arch35 with NT row-major weights.

BF16 GEMM writes FP32 logits; MXFP8 GEMM writes BF16 activations. MXFP8
operands carry the vendor's packed UE8M0 scale layout (group size 32).
Callers prepare weights before graph capture. Empty batches launch no kernels.
"""

import torch


def npu_bf16_gemm(x: torch.Tensor, weight: torch.Tensor, *, out=None):
    import deep_gemm

    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
    shape = (x.shape[0], weight.shape[0])
    if (
        out is None
        or out.shape != shape
        or out.dtype != torch.float32
        or out.device != x.device
        or not out.is_contiguous()
    ):
        out = x.new_empty(shape, dtype=torch.float32)
    if x.shape[0]:
        deep_gemm.bf16_gemm_nt(x.contiguous(), weight, out)
    return out


def npu_fp8_gemm(activation, weight):
    import deep_gemm

    x, _ = activation
    w, _ = weight
    out = x.new_empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16)
    if x.shape[0]:
        deep_gemm.fp8_gemm_nt(activation, weight, out, recipe=(1, 1, 32))
    return out
