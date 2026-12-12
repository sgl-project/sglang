from __future__ import annotations

import torch


def use_torch_reference(device: torch.device) -> bool:
    """Whether ``device`` lacks the graph-capturable CUDA-JIT canary kernels.

    The write / verify / plan-entries kernels are CUDA-JIT only; HIP keeps them
    since torch reports it as ``"cuda"``. Every other device falls back to host-syncing
    code (the torch references, or the XPU tensor fallback), so this also gates the
    decode-graph refusal in ``srt/kv_canary/api.py``.
    """
    return device.type != "cuda"


def use_tensor_fallback(device: torch.device) -> bool:
    """Whether ``device`` runs the on-device tensor fallback instead of the torch references.

    Implies ``use_torch_reference(device)``: the fallback host-syncs on every launch, so it
    is no more graph-capturable than the references are.
    """
    return device.type == "xpu"
