"""Convolution weight refresh for Ascend GDN and KDA."""

import torch

from sglang.srt.layers.radix_linear_attention import RadixLinearAttention


def _find_conv_weight_layers(model: torch.nn.Module):
    for module in model.modules():
        attn = getattr(module, "attn", None)
        if not isinstance(attn, RadixLinearAttention):
            continue
        conv1d = getattr(module, "conv1d", None)
        if conv1d is None:
            conv1d = getattr(module, "qkv_conv1d", None)
        if conv1d is not None:
            yield attn, conv1d


def refresh_conv_weights(model: torch.nn.Module) -> None:
    # Online updates preserve the module tree, but can replace weights. Keep
    # only layer references, including an empty result for other models.
    layers = getattr(model, "_npu_conv_weight_layers", None)
    if layers is None:
        layers = model._npu_conv_weight_layers = tuple(_find_conv_weight_layers(model))

    for attn, conv1d in layers:
        attn.refresh_conv_weights(conv1d.weight)
        cached = getattr(attn, "_conv_weights_t", None)
        if cached is None:
            continue
        with torch.inference_mode():
            transposed = attn.conv_weights.transpose(0, 1)
            if cached.shape != transposed.shape or cached.device != transposed.device:
                raise ValueError(
                    "An online update must preserve convolution weight shape and device"
                )
            # Captured NPU graphs still read this buffer by address.
            cached.copy_(transposed)
