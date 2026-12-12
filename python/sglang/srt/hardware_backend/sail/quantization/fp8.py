"""SAIL channelwise FP8 linear execution and its semantic fallback boundary."""

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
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
):
    """Return None when row scales, padding or bias need the community path."""
    if not (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
        and get_device_sm() >= 89
        and weight_scale.numel() == weight.shape[1]
        and bias is None
        and x_scale.numel() == qinput.shape[0]
        and qinput.shape[0] == input_rows
    ):
        return None
    # Keep the registered custom-op boundary used by torch.compile.
    from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16

    out = torch.empty(
        (input_rows, weight.shape[1]), dtype=torch.bfloat16, device=qinput.device
    )
    gemm_nt_f8f8bf16(qinput, x_scale.reshape(-1, 1), weight.t(), weight_scale, out)
    return out.view(*output_shape).to(output_dtype)
