"""Shared FP32 SwiGLU reference helper for INT8 activation-quantization tests."""

import torch
import torch.nn.functional as F


def swiglu_fp32_ref(
    gateup: torch.Tensor, swiglu_limit: float | None = None
) -> torch.Tensor:
    half = gateup.shape[-1] // 2
    gate = gateup[..., :half].float()
    up = gateup[..., half:].float()
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate) * up
