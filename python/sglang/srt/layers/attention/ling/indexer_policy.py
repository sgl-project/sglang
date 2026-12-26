"""Numerical policies shared by Ling indexers, without execution or cache state."""

import torch


def build_ling_k_norm(
    head_dim, norm_type, eps, *, rms_weight_dtype=None, layer_dtype=torch.float32
):
    from sglang.srt.layers.layernorm import LayerNorm, RMSNorm

    normalized = {
        "rms": "RMSNorm",
        "rmsnorm": "RMSNorm",
        "layer": "LayerNorm",
        "layernorm": "LayerNorm",
    }.get(str(norm_type).lower())
    if normalized == "RMSNorm":
        norm = RMSNorm(head_dim, eps=eps, weight_dtype=rms_weight_dtype)
    elif normalized == "LayerNorm":
        norm = LayerNorm(head_dim, eps=eps, dtype=layer_dtype)
    else:
        raise ValueError(f"Unsupported indexer K normalization: {norm_type!r}")
    return normalized, norm


def project_ling_head_gate(
    x: torch.Tensor, weight: torch.Tensor, *, round_to_bf16: bool = False
) -> torch.Tensor:
    from sglang.srt.layers import deep_gemm_wrapper

    if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        out = torch.empty(
            (x.shape[0], weight.shape[0]), dtype=torch.float32, device=x.device
        )
        deep_gemm_wrapper.gemm_nt_bf16bf16f32(x, weight, out)
        return out.to(torch.bfloat16).float() if round_to_bf16 else out
    return torch.nn.functional.linear(x, weight).float()


def prepare_csa_inputs(x):
    """Restore BF16 activations for the model's linear methods and CSA gates.

    Tuples carry floating scalar, per-token or per-group scales. The third
    item is an output dtype or a BF16 passthrough, but gates retain the values
    reconstructed from payload * scale. Projections consume the same BF16
    values so their linear method owns activation quantization and layouts.
    Packed integer UE8M0/MXFP8 scales require a separate declared protocol.
    """
    if isinstance(x, torch.Tensor):
        if x.dtype != torch.bfloat16:
            raise TypeError(f"Ling CSA activations must be BF16, got {x.dtype}")
        return x, x
    if not isinstance(x, tuple) or len(x) not in (2, 3):
        raise TypeError(
            "Ling CSA expects BF16 or (FP8, scale[, dtype/BF16 passthrough])"
        )
    payload, scale = x[:2]
    fp8_types = (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)
    if (
        not isinstance(payload, torch.Tensor)
        or payload.ndim != 2
        or payload.dtype not in fp8_types
    ):
        raise TypeError(
            "Ling CSA quantized input must have a two-dimensional FP8 payload"
        )
    if not isinstance(scale, torch.Tensor) or not scale.dtype.is_floating_point:
        raise TypeError("Ling CSA requires explicit floating dequantization scales")
    if scale.device != payload.device:
        raise ValueError("Ling CSA payload and scales must be on the same device")
    if len(x) == 3:
        third = x[2]
        if isinstance(third, torch.dtype):
            if third != torch.bfloat16:
                raise TypeError("Ling CSA requires BF16 projection output")
        elif isinstance(third, torch.Tensor):
            if (
                third.dtype != torch.bfloat16
                or third.shape != payload.shape
                or third.device != payload.device
            ):
                raise ValueError("Ling CSA BF16 passthrough must match the FP8 payload")
        else:
            raise TypeError("Unknown Ling CSA quantized input producer protocol")
    rows, width = payload.shape
    if scale.numel() == 1:
        restored = payload.float() * scale.float().reshape(())
    elif scale.ndim == 1 and scale.shape[0] == rows:
        restored = payload.float() * scale.float().unsqueeze(-1)
    elif (
        scale.ndim == 2
        and scale.shape[0] == rows
        and scale.shape[1] > 0
        and width % scale.shape[1] == 0
    ):
        groups = scale.shape[1]
        restored = (
            payload.float().reshape(rows, groups, width // groups)
            * scale.float().unsqueeze(-1)
        ).reshape(rows, width)
    else:
        raise ValueError(
            f"Unsupported Ling CSA scale shape {tuple(scale.shape)} for {tuple(payload.shape)}"
        )
    bf16_input = restored.to(torch.bfloat16)
    return bf16_input, bf16_input
