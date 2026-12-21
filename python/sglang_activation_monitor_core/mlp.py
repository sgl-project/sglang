import torch
import torch.nn.functional as F

_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def mlp_scores_into(
    hidden: torch.Tensor,
    out: torch.Tensor,
    *,
    feature_weight: torch.Tensor,
    feature_bias: torch.Tensor,
    readout_weight: torch.Tensor,
    readout_bias: torch.Tensor,
    compute_dtype: torch.dtype,
    normalization,
    norm_weight: torch.Tensor | None,
) -> None:
    """Preserve checkpoint rounding and the native 1024-row scratch partition.

    Callers allocate FP32 output storage and place/cast weights before capture.
    This function writes only the active output rows and never changes hidden.
    """
    with torch.autocast(hidden.device.type, enabled=False):
        for start in range(0, hidden.shape[0], 1024):
            end = min(start + 1024, hidden.shape[0])
            value = hidden[start:end].flatten(1)
            if normalization is not None:
                value = value.to(_TORCH_DTYPES[normalization.input_dtype])
                value = F.rms_norm(
                    value.float(),
                    (value.shape[-1],),
                    norm_weight,
                    normalization.epsilon,
                ).to(value.dtype)
                value = value.to(_TORCH_DTYPES[normalization.output_dtype])
            features = F.gelu(
                F.linear(value.to(compute_dtype), feature_weight, feature_bias)
            )
            torch.mm(features.float(), readout_weight.t(), out=out[start:end])
            out[start:end].add_(readout_bias)
