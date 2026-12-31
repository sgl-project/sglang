"""Decode-only W8 (int8 + UE8M0 block-32) weight copy for Mistral 5 BF16 linears.

On bandwidth-bound decode the BF16 trunk linears (GDP mixer, shared experts,
dense MLP, DSA attention) re-read all weights every token. Keeping a packed
int8 + UE8M0 block-32 copy beside the BF16 weight halves the decode read and
dequantizes inside a Triton GEMV; prefill and wider batches keep using the
original BF16 weight.

Enabled by ``SGLANG_MISTRAL5_W8_DECODE=1`` (default off).
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.gemm.fp8w_block32_gemv import (
    fp8w_block32_gemv,
    quantize_fp8w_block32,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

_MX_BLOCK = 32
_MAX_M = 8
_WARMED: set = set()


def fp8w_enabled() -> bool:
    return envs.SGLANG_MISTRAL5_W8_DECODE.get()


def _warmup_gemv(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> None:
    """Compile the kernel for each decode M variant before graph capture."""
    key = (w_u8.shape[0] >= 8192, w_u8.shape[0] % 16, w_u8.shape[1], w_u8.device)
    if key in _WARMED:
        return
    _WARMED.add(key)
    k = w_u8.shape[1]
    n = w_u8.shape[0]
    out = torch.empty((_MAX_M, n), dtype=torch.bfloat16, device=w_u8.device)
    for m in (1, 2, 4, 8):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w_u8.device)
        fp8w_block32_gemv(x, w_u8, scale_u8, out=out[:m])


def _eligible_weight(w: torch.Tensor) -> bool:
    return (
        w.dim() == 2
        and w.dtype == torch.bfloat16
        and w.is_cuda
        and w.shape[0] > 0
        and w.shape[1] % _MX_BLOCK == 0
    )


class Mistral5Fp8wLinearMethod(UnquantizedLinearMethod):
    """BF16 linear with an optional W8 copy for decode GEMV."""

    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix

    def _selected(self) -> bool:
        # Router logits pick experts; keep their full BF16 precision.
        return fp8w_enabled() and not self.prefix.endswith(".gate")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        layer.fp8w_weight = None
        layer.fp8w_scale = None
        if not self._selected():
            return
        w = layer.weight.data
        if not _eligible_weight(w):
            return
        w_u8, scale_u8 = quantize_fp8w_block32(w)
        layer.fp8w_weight = w_u8
        layer.fp8w_scale = scale_u8
        _warmup_gemv(w_u8, scale_u8)

    def _gemv_applies(self, layer: torch.nn.Module, x: torch.Tensor, bias) -> bool:
        w_u8: Optional[torch.Tensor] = layer.fp8w_weight
        return (
            w_u8 is not None
            and bias is None
            and x.dim() == 2
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[1] == w_u8.shape[1]
            and 0 < x.shape[0] <= _MAX_M
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._gemv_applies(layer, x, bias):
            return fp8w_block32_gemv(x, layer.fp8w_weight, layer.fp8w_scale)
        return super().apply(layer, x, bias)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self._gemv_applies(layer, x, bias)
            and output.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.shape == (x.shape[0], layer.fp8w_weight.shape[0])
        ):
            return fp8w_block32_gemv(x, layer.fp8w_weight, layer.fp8w_scale, out=output)
        return super().apply_into(layer, x, output, bias)


def prepare_fp8w_lm_head(lm_head: torch.nn.Module) -> None:
    """Attach the W8 copy and a matching quant method to the LM head."""
    if not fp8w_enabled():
        return
    w = lm_head.weight
    if not _eligible_weight(w):
        return
    w_u8, scale_u8 = quantize_fp8w_block32(w.data)
    lm_head.fp8w_weight = w_u8
    lm_head.fp8w_scale = scale_u8
    lm_head.quant_method = Mistral5Fp8wLinearMethod("lm_head")
    _warmup_gemv(w_u8, scale_u8)
