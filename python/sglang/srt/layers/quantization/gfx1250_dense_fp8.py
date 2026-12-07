"""gfx1250: FP8 weights for BF16-checkpoint dense linears (GPT-OSS qkv_proj, and o_proj with
SGLANG_GFX1250_GPT_OSS_DENSE_FP8_O_PROJ), opt-in via SGLANG_GFX1250_GPT_OSS_DENSE_FP8.

The BF16 weight loads as usual, then becomes e4m3fn per output channel; activations are e4m3fn per token,
either handed over by the fused norm (an ``(x_fp8, x_scale)`` tuple from the ``"fp8_per_token"`` read) or
quantized here. The GEMM is AITER's gluon ptpc kernel: FP32 accumulation, ``acc * x_scale[m] * w_scale[n]``,
BF16 bias in the epilogue.
"""

import torch
from torch.nn.parameter import Parameter

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.utils import is_gfx1250_supported, is_hip

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0  # e4m3fn (OCP), the FP8 type of gfx1250
# Same floor as AITER's per-token quantizers (aiter kAmaxFloor), so an all-zero row gets a finite scale.
AMAX_FLOOR = 1e-10


def dense_fp8_enabled() -> bool:
    return (
        envs.SGLANG_GFX1250_GPT_OSS_DENSE_FP8.get()
        and envs.SGLANG_USE_AITER.get()
        and is_hip()
        and is_gfx1250_supported()
    )


def dense_fp8_o_proj_enabled() -> bool:
    return dense_fp8_enabled() and envs.SGLANG_GFX1250_GPT_OSS_DENSE_FP8_O_PROJ.get()


def quantize_weight_per_channel(
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, K] BF16 -> (e4m3fn [N, K], fp32 [N]); scale = max(row amax, 1e-10) / 448, RNE, saturating."""
    w = weight.float()
    scale = w.abs().amax(dim=1).clamp_min(AMAX_FLOOR) / FP8_MAX
    return (w / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale.contiguous()


def _reject_reload(*args, **kwargs):
    raise NotImplementedError(
        "SGLANG_GFX1250_GPT_OSS_DENSE_FP8 replaced this BF16 weight by FP8 at load; reloading weights is not supported"
    )


class Gfx1250DenseFp8LinearMethod(UnquantizedLinearMethod):
    """Loads like UnquantizedLinearMethod, then serves the weight as FP8 (per output channel)."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Some loaders call this twice; the second call must not requantize FP8 bytes.
        if layer.weight.dtype == FP8:
            return
        assert layer.weight.dtype == torch.bfloat16 and layer.weight.dim() == 2
        weight, scale = quantize_weight_per_channel(layer.weight.data)
        layer.weight = Parameter(weight, requires_grad=False)
        layer.weight.weight_loader = _reject_reload
        layer.weight_scale = Parameter(scale, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from aiter.ops.triton.gemm.basic.gemm_a8w8 import gemm_a8w8

        if isinstance(x, tuple):
            x_fp8, x_scale = x[0], x[1]
        else:
            x_fp8, x_scale = quantize_activation_per_token(x)
        return gemm_a8w8(
            x_fp8,
            layer.weight,
            x_scale,
            layer.weight_scale,
            bias,
            torch.bfloat16,
            backend="gluon",
        )


def quantize_activation_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, K] BF16 -> (e4m3fn [M, K], fp32 [M, 1]) through AITER's dynamic per-token quant (same scale contract)."""
    from aiter.ops.quant import per_token_quant_hip

    assert x.dim() == 2 and x.dtype == torch.bfloat16
    return per_token_quant_hip(x, quant_dtype=FP8)


def use_dense_fp8(*linears: torch.nn.Module) -> None:
    """Switch BF16 linears built with UnquantizedLinearMethod to FP8 weights; call before weights load."""
    for linear in linears:
        if type(linear.quant_method) is not UnquantizedLinearMethod:
            raise TypeError(
                f"SGLANG_GFX1250_GPT_OSS_DENSE_FP8 needs an unquantized BF16 linear, got {type(linear.quant_method).__name__}"
            )
        linear.quant_method = Gfx1250DenseFp8LinearMethod()
