"""DeepGEMM-Ascend GEMMs for arch35 with NT row-major weights.

BF16 GEMM writes FP32 (or BF16) logits; MXFP8 GEMM writes BF16 activations.
MXFP8 operands carry the vendor's packed UE8M0 scale layout (group size 32).
Callers prepare weights before graph capture. Empty batches launch no kernels.
"""

import sys

import torch

_SYS_MODULES = sys.modules


def _get_deep_gemm():
    # Look up sys.modules dynamically so tests swapping deep_gemm in setUp()
    # take effect without per-call import overhead in production.
    mod = _SYS_MODULES.get("deep_gemm")
    if mod is None:
        import deep_gemm as mod
    return mod


def npu_bf16_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out=None,
    out_dtype: torch.dtype = torch.float32,
):
    assert out_dtype in (torch.float32, torch.bfloat16)
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.ndim == weight.ndim == 2 and x.shape[1] == weight.shape[1]
    shape = (x.shape[0], weight.shape[0])
    if (
        out is None
        or out.shape != shape
        or out.dtype != out_dtype
        or out.device != x.device
        or not out.is_contiguous()
    ):
        out = x.new_empty(shape, dtype=out_dtype)
    if x.shape[0]:
        x_contig = x if x.is_contiguous() else x.contiguous()
        _get_deep_gemm().bf16_gemm_nt(x_contig, weight, out)
    return out


def npu_fp8_gemm(activation, weight, *, out=None):
    x, _ = activation
    w, _ = weight
    shape = (x.shape[0], w.shape[0])
    if (
        out is None
        or out.shape != shape
        or out.dtype != torch.bfloat16
        or out.device != x.device
        or not out.is_contiguous()
    ):
        out = x.new_empty(shape, dtype=torch.bfloat16)
    if x.shape[0]:
        _get_deep_gemm().fp8_gemm_nt(activation, weight, out, recipe=(1, 1, 32))
    return out
