"""DSV4.1-Flash projection selection and load-time DeepGEMM weight preparation."""

import logging
from typing import Literal

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)


def projection_enabled(
    config, *, projection: Literal["lm_head", "wq_b", "engram", "dspark_main"]
) -> bool:
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    flag = {
        "lm_head": envs.SGLANG_NPU_DSV41_BF16_LM_HEAD,
        "wq_b": envs.SGLANG_NPU_DSV41_FP8_WQ_B,
        "engram": envs.SGLANG_NPU_DSV41_FP8_ENGRAM,
        "dspark_main": envs.SGLANG_NPU_DSV41_FP8_DSPARK_MAIN_PROJ,
    }[projection]
    if not (
        flag.get()
        and getattr(config, "model_type", None) == "deepseek_v41"
        and getattr(config, "hidden_size", None) == 5120
        and is_npu_arch35()
    ):
        return False
    try:
        import deep_gemm
    except ImportError:
        logger.warning("%s requested but DeepGEMM-Ascend is unavailable", flag.name)
        return False
    entry = "bf16_gemm_nt" if projection == "lm_head" else "fp8_gemm_nt"
    enabled = callable(getattr(deep_gemm, entry, None))
    if not enabled:
        logger.warning("DeepGEMM-Ascend has no %s; keeping existing projection", entry)
    return enabled


def prepare_fp8_projection(layer, *, input_size: int, output_size: int):
    """Keep FP8 bytes and decode scales; never requantize checkpoint weights.

    Accept checkpoint [N,K]/[N,K/32], paired [N,K]/[N,K/64,2],
    and processed CANN [K,N]/[K/64,N,2].
    Unsupported quantization formats keep their existing linear implementation.
    """
    weight = layer.weight.detach()
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if weight.dtype != torch.float8_e4m3fn or scale is None or input_size % 64:
        return None
    ue8m0 = scale.dtype in (torch.uint8, torch.float8_e8m0fnu) or getattr(
        scale, "format_ue8m0", False
    )
    scale = scale.detach()
    if weight.shape == (input_size, output_size) and scale.shape == (
        input_size // 64,
        output_size,
        2,
    ):
        weight = weight.T
        scale = scale.transpose(0, 1).reshape(output_size, -1)
    if weight.shape != (output_size, input_size):
        return None
    if scale.shape == (output_size, input_size // 64, 2):
        scale = scale.reshape(output_size, input_size // 32)
    if scale.shape != (output_size, input_size // 32):
        # UE8M0 block checkpoints can be expanded to group-32 without changing
        # the FP8 payload. Arbitrary FP32 block scales keep the original path.
        method = getattr(layer, "quant_method", None)
        config = getattr(method, "quant_config", None)
        block = getattr(config, "weight_block_size", None)
        ue8m0 = ue8m0 or getattr(config, "scale_fmt", None) == "ue8m0"
        if not ue8m0 or block is None or block[1] % 32:
            return None
        bn, bk = block
        if scale.shape != ((output_size + bn - 1) // bn, input_size // bk):
            return None
        scale = scale.repeat_interleave(bn, 0)[:output_size].repeat_interleave(
            bk // 32, 1
        )
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        scale = (scale.to(torch.int32) << 23).view(torch.float32)
    elif scale.dtype != torch.float32:
        return None
    # DeepGEMM's scale packer only consumes UE8M0 (sign-free, mantissa-free)
    # values. Validate every accepted layout, including [N, K/32] and
    # [N, K/64, 2], so arbitrary FP32 scales never reach the UE8M0 packer.
    bits = scale.contiguous().view(torch.int32)
    if (bits & 0x807FFFFF).any().item():
        return None
    import deep_gemm

    # Scale is already [N, K/32], including after block-scale expansion above.
    # B's row granularity is 1; 32 would require only ceil(N/32) input rows.
    packed = deep_gemm.transform_sf_into_required_layout(
        scale.contiguous(), output_size, input_size, recipe=(1, 1, 32), is_sfa=False
    )
    return weight.contiguous(), packed


def apply_fp8_projection(layer, x):
    """Use prepared FP8 weights; preserve the ordinary linear API otherwise."""
    weight = getattr(layer, "_npu_deepgemm_weight", None)
    if weight is None:
        return layer(x)
    from sglang.kernels.ops.gemm.npu_deep_gemm import npu_fp8_gemm

    if isinstance(x, tuple):
        qx, scale = x
        shape = qx.shape
        if not qx.numel():
            return (
                qx.new_empty((*shape[:-1], weight[0].shape[0]), dtype=torch.bfloat16),
                None,
            )
    else:
        if x.dtype != torch.bfloat16:
            return layer(x)
        shape = x.shape
        if not x.numel():
            return x.new_empty((*shape[:-1], weight[0].shape[0])), None
        # Retain CANN's existing dynamic quantization algorithm. Only GEMM and
        # its scale layout change; no extra rounding of the activation is added.
        qx, scale = torch.ops.npu.npu_dynamic_mx_quant(
            x.reshape(-1, shape[-1]).contiguous(), dst_type=torch.float8_e4m3fn
        )
    if scale.dtype != torch.int16:
        scale = scale.contiguous().view(torch.int16).reshape(qx.shape[0], -1)
    # DeepGEMM consumes paired exponent words in MN-major layout.
    if scale.stride(0) != 1:
        scale = scale.T.contiguous().T
    result = npu_fp8_gemm((qx, scale), weight)
    return result.reshape(*shape[:-1], result.shape[-1]), None


def can_use_bf16_head(x, weight) -> bool:
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and weight.is_contiguous()
        and weight.shape[1] % 64 == 0
        and weight.shape[0] % 16 == 0
    )
