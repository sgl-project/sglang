from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput


def low_latency_mxfp8_supported() -> bool:
    try:
        from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
    except ImportError:
        return False
    return bool(mxfp8_ll.supported())


def low_latency_mxfp8_linear(
    x: torch.Tensor | Mxfp8SwizzledInput,
    weight: torch.Tensor,
    weight_scale: Optional[torch.Tensor],
    *,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """``x @ weight.T`` on FlashInfer's cutedsl low-latency MXFP8 GEMM for 1-8 rows,
    or None where it does not apply."""
    rows = (x.data if isinstance(x, Mxfp8SwizzledInput) else x).shape[0]
    if (
        weight_scale is None
        or not 0 < rows <= 8
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
        or weight.shape[1] % 128
    ):
        return None
    try:
        from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll
    except ImportError:
        return None
    if not mxfp8_ll.supported():
        return None
    if isinstance(x, torch.Tensor):
        q, sf = mxfp8_ll.quantize(x.contiguous())
    else:
        q, sf = x
    valid_out = (
        out
        if (
            out is not None
            and out.shape == (rows, weight.shape[0])
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.device == weight.device
        )
        else None
    )
    return mxfp8_ll.linear(q, sf.reshape(-1), weight, weight_scale, out=valid_out)
