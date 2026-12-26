from __future__ import annotations

import torch


def use_torch_reference(device: torch.device) -> bool:
    """Whether a canary launcher must fall back to its byte-equal torch reference.

    The canary kernels are CUDA-JIT on CUDA (HIP keeps them since torch reports it
    as ``"cuda"``) and AOT ops in sgl-kernel-xpu on XPU. CPU / anything else falls back.
    """
    return device.type not in ("cuda", "xpu")
