import torch

from sglang.kernels.ops.moe.inkling2_moe import _sm_count, routed_quant_module


def _routed_gemm(
    device,
    rows,
    weight,
    scales,
    counts,
    offsets,
    schedule,
    quantize,
    *,
    max_expert_rows=None,
    out_dtype=torch.float32,
    weight_scale_params=None,
):
    """Grouped NVFP4 GEMM of rows that quantize(module, values, x_scales, amax,
    sm_count) writes, with the activation scales laid out as one 128-row scale
    block run per expert. Returns the output tensor (FP32 accumulator by default,
    or scaled out_dtype when weight_scale_params=(w_amax, w_denominator) is
    provided) and the per-row amax."""
    # CuTe DSL (CUDA-only): imported on use, so ROCm can import this module.
    from sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 import routed_swap_matmul

    experts, output_size, packed_width = weight.shape
    width = packed_width * 2
    sm_count = _sm_count(device)
    scale_rows = (rows + 127 * experts + 127) // 128 * 128
    x_scales = torch.empty(scale_rows * (width // 16), dtype=torch.uint8, device=device)
    values = torch.empty((rows, packed_width), dtype=torch.uint8, device=device)
    amax = torch.empty(rows, dtype=torch.float32, device=device)
    quantize(routed_quant_module(width), values, x_scales, amax, sm_count)
    out = torch.empty((rows, output_size), dtype=out_dtype, device=device)
    scale_params = (
        (amax, weight_scale_params[0], weight_scale_params[1])
        if weight_scale_params is not None
        else None
    )
    routed_swap_matmul(
        values,
        x_scales,
        weight,
        scales,
        counts,
        offsets,
        schedule,
        out,
        max_expert_rows=max_expert_rows,
        scale_params=scale_params,
    )
    return out, amax


def routed_expert_matmul(
    x,
    dst2src,
    top_k,
    weight,
    scales,
    counts,
    offsets,
    schedule,
    *,
    max_expert_rows=None,
    out_dtype=torch.float32,
    weight_scale_params=None,
):
    """Grouped NVFP4 GEMM of the routed token rows of x (row r reads token
    dst2src[r] // top_k). Returns the output tensor (unscaled FP32 accumulator
    by default, or scaled out_dtype when weight_scale_params=(w_amax,
    w_denominator) is provided) and per-row amax; rows outside
    offsets[0]..offsets[-1] are left unset.

    max_expert_rows must bound counts[e] for every local expert e. It is an
    unchecked precondition: understating it can corrupt output. x.shape[0] is
    a valid bound only when each token's top-k expert IDs are distinct; duplicate
    IDs count as separate rows. Leave the bound as None when it is unknown.
    """

    def quantize(module, values, x_scales, amax, sm_count):
        module.quantize(x, dst2src, values, x_scales, amax, offsets, top_k, sm_count)

    return _routed_gemm(
        x.device,
        dst2src.numel(),
        weight,
        scales,
        counts,
        offsets,
        schedule,
        quantize,
        max_expert_rows=max_expert_rows,
        out_dtype=out_dtype,
        weight_scale_params=weight_scale_params,
    )


def routed_swiglu_expert_matmul(
    accumulator,
    accumulator_amax,
    accumulator_weight_amax,
    accumulator_weight_denominator,
    gammas,
    gate_cap,
    up_cap,
    weight,
    scales,
    counts,
    offsets,
    out_dtype,
    schedule,
    *,
    max_expert_rows=None,
    gemm_out_dtype=torch.float32,
    weight_scale_params=None,
):
    """Scale the previous GEMM's accumulator (or consume an already-scaled BF16
    activation directly), apply capped swiglu, quantize, and run the next
    grouped NVFP4 GEMM, for rows in offsets[0]..offsets[-1].

    max_expert_rows must bound counts[e] for every local expert e. It is an
    unchecked precondition: understating it can corrupt output. The original
    input token count is a valid bound only when each token's top-k expert IDs
    are distinct; duplicate IDs count as separate rows. Leave the bound as None
    when it is unknown.
    """
    if out_dtype != torch.bfloat16:
        raise ValueError("Routed NVFP4 swiglu rounds activations to bfloat16")

    def quantize(module, values, x_scales, amax, sm_count):
        if accumulator.dtype == torch.bfloat16:
            module.swiglu_quantize_bf16(
                accumulator,
                gammas,
                values,
                x_scales,
                amax,
                offsets,
                gate_cap,
                up_cap,
                sm_count,
            )
        else:
            module.swiglu_quantize(
                accumulator,
                accumulator_amax,
                accumulator_weight_amax,
                accumulator_weight_denominator,
                gammas,
                values,
                x_scales,
                amax,
                offsets,
                gate_cap,
                up_cap,
                sm_count,
            )

    return _routed_gemm(
        accumulator.device,
        accumulator.shape[0],
        weight,
        scales,
        counts,
        offsets,
        schedule,
        quantize,
        max_expert_rows=max_expert_rows,
        out_dtype=gemm_out_dtype,
        weight_scale_params=weight_scale_params,
    )
