"""SAIL channelwise FP8 linear execution and its semantic fallback boundary."""

import torch

from sglang.srt.utils import get_device_sm


def try_channelwise_fp8_linear(
    qinput,
    x_scale,
    weight,
    weight_scale,
    bias,
    input_rows,
    output_shape,
    output_dtype,
    *,
    gemm,
):
    """Return None when row scales, padding or bias need the community path."""
    if not (
        get_device_sm() >= 89
        and weight_scale.numel() == weight.shape[1]
        and bias is None
        and x_scale.numel() == qinput.shape[0]
        and qinput.shape[0] == input_rows
    ):
        return None
    # The caller supplies the registered custom-op boundary used by torch.compile.
    out = torch.empty(
        (input_rows, weight.shape[1]), dtype=torch.bfloat16, device=qinput.device
    )
    gemm(qinput, x_scale.reshape(-1, 1), weight.t(), weight_scale, out)
    return out.view(*output_shape).to(output_dtype)
