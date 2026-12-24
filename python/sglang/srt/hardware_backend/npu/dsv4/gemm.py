"""DSV4.1-Flash projection selection and load-time DeepGEMM weight preparation."""

import logging
from typing import Literal

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Marker consumed by weight_updater.py: online weight updates cannot refresh
# derived caches created from post-processed weights, so reject them loudly.
DEEPGEMM_CACHE_ERROR = (
    "DeepGEMM derived weight caches are not updated by online weight updates; "
    "reload the model instead."
)

_WARNED_KEYS: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _WARNED_KEYS:
        _WARNED_KEYS.add(key)
        logger.warning(message, *args)


def mark_derived_weight_cache(module, active: bool) -> None:
    """Declare that ``module`` has a derived DeepGEMM cache weight_updater
    cannot refresh. Clear only our own marker so unrelated caches survive."""
    if active:
        module._derived_weight_cache_error = DEEPGEMM_CACHE_ERROR
    elif getattr(module, "_derived_weight_cache_error", None) == DEEPGEMM_CACHE_ERROR:
        del module._derived_weight_cache_error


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
        _warn_once(
            "missing:deep_gemm",
            "DeepGEMM-Ascend is unavailable; keeping existing DSV4.1 projections",
        )
        return False
    entry = "bf16_gemm_nt" if projection == "lm_head" else "fp8_gemm_nt"
    if not callable(getattr(deep_gemm, entry, None)):
        _warn_once(
            f"missing_entry:{entry}",
            "DeepGEMM-Ascend has no %s; keeping existing projection",
            entry,
        )
        return False
    if projection != "lm_head" and not callable(
        getattr(deep_gemm, "transform_sf_into_required_layout", None)
    ):
        _warn_once(
            "missing_transform_sf",
            "DeepGEMM-Ascend has no transform_sf_into_required_layout; "
            "keeping existing FP8 projection",
        )
        return False
    return True


def prepare_fp8_projection(layer, *, input_size: int, output_size: int):
    """Keep FP8 bytes and decode scales; never requantize checkpoint weights.

    Accept checkpoint [N,K]/[N,K/32], paired [N,K]/[N,K/64,2],
    and processed CANN [K,N]/[K/64,N,2].
    Unsupported quantization formats keep their existing linear implementation.
    """
    if getattr(layer, "bias", None) is not None or getattr(
        layer, "gather_output", False
    ):
        return None
    weight = getattr(layer, "weight", None)
    if weight is None or not torch.is_tensor(weight):
        return None
    weight = weight.detach()
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if (
        weight.dtype != torch.float8_e4m3fn
        or not torch.is_tensor(scale)
        or input_size % 64
    ):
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
        if not ue8m0 or block is None or block[1] % 32 or input_size % block[1]:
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
    try:
        import deep_gemm
    except ImportError:
        return None
    transform = getattr(deep_gemm, "transform_sf_into_required_layout", None)
    if not callable(transform):
        return None

    # Scale is already [N, K/32], including after block-scale expansion above.
    # B's row granularity is 1; 32 would require only ceil(N/32) input rows.
    packed = transform(
        scale.contiguous(), output_size, input_size, recipe=(1, 1, 32), is_sfa=False
    )
    return weight.contiguous(), packed


def _fallback_projection(layer, x):
    # LoRA wrappers and sharded layers (e.g. CP decode attn-TP) invalidate the
    # cached preparation. Fall back to the original linear implementation.
    if isinstance(x, tuple) and (
        hasattr(layer, "base_layer") or getattr(layer, "lora_active", False)
    ):
        # LoRA wrappers take the raw hidden states, not a prequantized pair.
        return layer(x[0])
    return layer(x)


def _cached_weight_matches_layer(layer, weight) -> bool:
    if not isinstance(weight, (tuple, list)) or len(weight) != 2:
        return False
    prepared = weight[0]
    if not torch.is_tensor(prepared) or prepared.ndim != 2:
        return False
    layer_weight = getattr(layer, "weight", None)
    if torch.is_tensor(layer_weight) and layer_weight.ndim == 2:
        out_features, in_features = prepared.shape
        if layer_weight.shape not in (
            (out_features, in_features),
            (in_features, out_features),
        ):
            return False
    return True


def _normalize_activation_scale(scale, qx_shape, qx2, input_size):
    """Normalize a pre-quantized MXFP8 activation scale to [M, K/64] int16.

    The caller may pass raw UE8M0 bytes (uint8/e8m0) or already packed int16
    words, with either the same leading dims as qx or flattened to [M, ...].
    Anything else is rejected so an FP32 scale is never reinterpreted as
    exponent bytes.
    """
    if not torch.is_tensor(scale) or scale.dtype not in (
        torch.uint8,
        torch.float8_e8m0fnu,
        torch.int16,
    ):
        return None
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.contiguous().view(torch.uint8)
    if scale.dtype == torch.uint8:
        if scale.ndim < 1 or scale.shape[-1] % 2:
            return None
        scale = scale.contiguous().view(torch.int16)
    if scale.ndim < 1:
        return None
    m = qx2.shape[0]
    if scale.ndim >= 2 and scale.shape[0] == m:
        scale = scale.reshape(m, -1)
    elif len(qx_shape) >= 2 and tuple(scale.shape[: len(qx_shape) - 1]) == tuple(
        qx_shape[:-1]
    ):
        scale = scale.reshape(m, -1)
    else:
        return None
    if scale.shape[1] != input_size // 64:
        return None
    return scale


def apply_fp8_projection(layer, x):
    """Use prepared FP8 weights; preserve the ordinary linear API otherwise."""
    weight = getattr(layer, "_npu_deepgemm_weight", None)
    if (
        weight is None
        or hasattr(layer, "base_layer")
        or getattr(layer, "lora_active", False)
    ):
        return _fallback_projection(layer, x)
    if not _cached_weight_matches_layer(layer, weight):
        return _fallback_projection(layer, x)
    from sglang.kernels.ops.gemm.npu_deep_gemm import npu_fp8_gemm

    input_size = weight[0].shape[1]
    if isinstance(x, tuple):
        qx, scale = x
        shape = qx.shape
        if qx.ndim < 2 or qx.shape[-1] != input_size:
            return _fallback_projection(layer, x)
        if not qx.numel():
            return (
                qx.new_empty((*shape[:-1], weight[0].shape[0]), dtype=torch.bfloat16),
                None,
            )
        qx2 = qx.reshape(-1, qx.shape[-1]).contiguous()
        scale = _normalize_activation_scale(scale, shape, qx2, input_size)
        if scale is None:
            return _fallback_projection(layer, x)
        qx = qx2
    else:
        if x.dtype != torch.bfloat16 or x.ndim < 2 or x.shape[-1] != input_size:
            return _fallback_projection(layer, x)
        shape = x.shape
        if not x.numel():
            return x.new_empty((*shape[:-1], weight[0].shape[0])), None
        # Retain CANN's existing dynamic quantization algorithm. Only GEMM and
        # its scale layout change; no extra rounding of the activation is added.
        qx, scale = torch.ops.npu.npu_dynamic_mx_quant(
            x.reshape(-1, shape[-1]).contiguous(), dst_type=torch.float8_e4m3fn
        )
        if not torch.is_tensor(qx) or qx.ndim != 2:
            return _fallback_projection(layer, x)
        qx = qx.reshape(-1, qx.shape[-1]).contiguous()
        scale = _normalize_activation_scale(scale, shape, qx, input_size)
        if scale is None:
            return _fallback_projection(layer, x)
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
