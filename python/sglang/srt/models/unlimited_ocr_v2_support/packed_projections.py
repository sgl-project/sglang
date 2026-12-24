"""Pack bias-free projections of one input into a single weight matrix."""

from typing import Optional, Sequence, Tuple

import torch

from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    get_bf16_gemm_backend,
)
from sglang.srt.utils import is_cuda


def pack_projections(
    projections: Sequence[torch.nn.Module],
) -> Optional[Tuple[torch.Tensor, Tuple[int, ...]]]:
    """Concatenate the projections' weights; each weight becomes a view into it.

    Returns the packed matrix and each projection's output width, or None,
    changing nothing, unless every projection is unquantized and bias-free, in
    one dtype, on an NVIDIA GPU with the default bf16 GEMM backend. The caller
    runs one ``F.linear`` over the packed matrix instead of the projections'
    own GEMMs.
    """
    if not is_cuda() or not get_bf16_gemm_backend().is_auto():
        return None
    weights = [p.weight.data for p in projections]
    if any(
        type(p.quant_method) is not UnquantizedLinearMethod
        or getattr(p, "bias", None) is not None
        or w.device.type != "cuda"
        or w.dtype != weights[0].dtype
        for p, w in zip(projections, weights)
    ):
        return None
    packed = torch.cat(weights, dim=0).contiguous()
    sizes = tuple(int(w.shape[0]) for w in weights)
    offset = 0
    for projection, size in zip(projections, sizes):
        projection.weight.data = packed[offset : offset + size]
        offset += size
    return packed, sizes
