"""Depthwise convolution with explicit logical history for isolated questions.

Layout contract: x is [1, channels, tokens], weight is [channels, taps],
prev[s - 1, t] is the packed index s steps before t, or -1 for zero padding.
The layout builder, not this operator, determines which report each question sees.
No backward is registered: use the reference for training.
"""


def _validate(x, weight, prev, activation):
    import torch

    if x.ndim != 3 or x.shape[0] != 1 or weight.ndim != 2:
        raise ValueError("Expected x [1,C,T] and weight [C,K]")
    if weight.shape[0] != x.shape[1] or not 1 <= weight.shape[1] <= 16:
        raise ValueError("Expected matching channels and 1..16 convolution taps")
    if prev.shape != (weight.shape[1] - 1, x.shape[2]):
        raise ValueError("Expected prev [K-1,T]")
    if prev.dtype not in (torch.int32, torch.int64):
        raise ValueError("History indices must be int32 or int64")
    if (
        x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or weight.dtype != x.dtype
    ):
        raise ValueError("Expected matching FP16, BF16 or FP32 inputs")
    if x.device != weight.device or x.device != prev.device:
        raise ValueError("Inputs must be on the same device")
    if activation not in (None, "silu"):
        raise ValueError("Supported activations: None, silu")


def reference(x, weight, prev, activation=None):
    """Readable Torch oracle, including rounding before the optional activation."""
    import torch
    import torch.nn.functional as F

    _validate(x, weight, prev, activation)
    if prev.numel() and bool(((prev < -1) | (prev >= x.shape[-1])).any()):
        raise ValueError("History index outside the packed sequence")
    value = x.float() * weight[:, -1, None].float()
    for shift in range(1, weight.shape[1]):
        index = prev[shift - 1]
        history = x.float()[..., index.clamp_min(0)]
        value = (
            value
            + torch.where(index >= 0, history, 0) * weight[:, -1 - shift, None].float()
        )
    value = value.to(x.dtype)
    return F.silu(value) if activation == "silu" else value


def isolated_conv(x, weight, prev, activation=None):
    """CUDA inference implementation; prev values must satisfy the layout contract.

    Metadata checks are host-only. Bounds masks protect memory accesses, but the
    caller must validate the logical layout before launching any model layers.
    """
    import torch

    _validate(x, weight, prev, activation)
    if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        raise ValueError("isolated_conv is inference-only; use reference for autograd")
    if x.device.type != "cuda":
        raise ValueError("The Triton isolated convolution requires CUDA")
    from .pplx_isolated_conv_triton import launch

    return launch(x, weight, prev, activation)
