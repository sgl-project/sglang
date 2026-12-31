import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _gemm_module():
    if not current_arch().is_sm(12):
        raise RuntimeError("inkling2_moe_gemm_lowm_sm120 requires NVIDIA SM12x")
    return load_jit(
        "inkling2_moe_gemm_lowm_sm120",
        cuda_files=["inkling2/moe_lowm_sm120.cuh"],
        cuda_wrappers=[
            (
                "nvfp4_gemm_lowm_scaled",
                "inkling2_moe_lowm_sm120::nvfp4_gemm_lowm_scaled",
            ),
            ("mxfp8_gemm_lowm", "inkling2_moe_lowm_sm120::mxfp8_gemm_lowm"),
        ],
    )


def nvfp4_expert_matmul_lowm_scaled(
    values, scales, weight, weight_scales, offsets, x_amax, w_amax, w_denom
):
    mod = _gemm_module()
    out = torch.empty(
        (values.shape[0], weight.shape[1]), dtype=torch.bfloat16, device=values.device
    )
    mod.nvfp4_gemm_lowm_scaled(
        values,
        weight,
        scales,
        weight_scales,
        out,
        offsets,
        x_amax,
        w_amax,
        w_denom,
    )
    return out


def mxfp8_expert_matmul_lowm(values, scales_cute_t, weight, weight_scales_raw, offsets):
    mod = _gemm_module()
    out = torch.empty(
        (values.shape[0], weight.shape[1]), dtype=torch.bfloat16, device=values.device
    )
    mod.mxfp8_gemm_lowm(
        values,
        weight,
        scales_cute_t.t(),
        weight_scales_raw,
        out,
        offsets,
    )
    return out
