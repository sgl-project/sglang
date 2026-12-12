"""SAIL channelwise FP8 linear execution and its semantic fallback boundary."""

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.utils import get_device_sm


def create_compressed_fp8_runner(method, backend, config) -> bool:
    """The ordinary SAIL DeepGEMM runner does not use FlashInfer's weight layout."""
    if not backend.is_deep_gemm():
        return False
    from sglang.srt.layers.moe import MoeRunner

    method.use_flashinfer_trtllm = False
    method.runner = MoeRunner(backend, config)
    return True


def try_run_compressed_fp8_moe(method, layer, dispatch_output):
    if not method.runner.runner_backend.is_deep_gemm():
        return None
    from compressed_tensors.quantization import QuantizationStrategy

    from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

    quant_info = DeepGemmMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        use_fp8=True,
        per_channel_quant=method.weight_quant.strategy == QuantizationStrategy.CHANNEL,
        w13_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        block_shape=method.weight_block_size if method.block_quant else None,
    )
    return method.runner.run(dispatch_output, quant_info)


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
