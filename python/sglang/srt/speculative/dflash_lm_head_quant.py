"""Online quantized DFLASH draft projection through the shared target lm_head.

Quantizes a copy of the target lm_head's original-vocab rows once before CUDA graph
capture into NVFP4 (Marlin W4A16, ~0.56 bytes/param) or per-row FP8 (~1 byte/param),
leaving ``lm_head.weight`` untouched in exact precision for target verification.
"""

from __future__ import annotations

import logging
from typing import Callable, Literal, Optional, Tuple

import msgspec
import torch
from torch import nn

logger = logging.getLogger(__name__)

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_NVFP4_MAX = float(torch.finfo(torch.float8_e4m3fn).max) * 6.0
# Rows per chunk when quantizing the draft lm_head: the extra memory stays near the
# quantized size instead of several full-precision copies of the head.
_FP8_QUANT_CHUNK_ROWS = 8192

_ONLINE_WEIGHT_UPDATE_ERROR = (
    "Online weight updates are not supported with "
    "--speculative-dflash-lm-head-dtype: the draft model uses a quantized copy "
    "of the target lm_head captured in CUDA graphs."
)


class DFlashDraftLmHeadCache(msgspec.Struct, frozen=True):
    """Prebuilt online-quantized copy of the target lm_head's original-vocab rows."""

    mode: Literal["fp8", "nvfp4"]
    num_org: int
    hidden_size: int
    # FP8 tensors (populated when mode == "fp8").
    w_fp8: Optional[torch.Tensor] = None
    w_scale_t: Optional[torch.Tensor] = None
    # NVFP4 Marlin tensors + kernel (populated when mode == "nvfp4").
    marlin_weight: Optional[torch.Tensor] = None
    marlin_weight_scale: Optional[torch.Tensor] = None
    marlin_weight_global_scale: Optional[torch.Tensor] = None
    marlin_workspace: Optional[torch.Tensor] = None
    marlin_apply: Optional[Callable[..., torch.Tensor]] = None


class _MarlinNVFP4Layer(nn.Module):
    """Temporary container matching the fields ``prepare_nvfp4_layer_for_marlin`` mutates."""

    def __init__(
        self,
        *,
        output_size_per_partition: int,
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_global_scale: torch.Tensor,
    ) -> None:
        super().__init__()
        self.output_size_per_partition = output_size_per_partition
        self.input_size_per_partition = input_size_per_partition
        self.params_dtype = params_dtype
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(weight_scale, requires_grad=False)
        self.weight_global_scale = nn.Parameter(
            weight_global_scale, requires_grad=False
        )
        self.workspace: Optional[torch.Tensor] = None


def fp8_quant_per_row(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row (dim=-1) symmetric FP8 E4M3 quantization. Returns (fp8, fp32 scale [rows, 1])."""
    amax = x.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_(min=1e-6)
    scale = amax / _FP8_MAX
    x_fp8 = (x.to(torch.float32) / scale).clamp_(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
    return x_fp8, scale


def _fp8_quant_rows_padded(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quant_per_row`` of ``w`` zero-padded to a multiple of 16 rows, written
    chunk by chunk into preallocated outputs."""
    n, k = w.shape
    pad = -n % 16
    w_fp8 = torch.empty(n + pad, k, dtype=_FP8_DTYPE, device=w.device)
    w_scale = torch.empty(n + pad, 1, dtype=torch.float32, device=w.device)
    for start in range(0, n, _FP8_QUANT_CHUNK_ROWS):
        end = min(start + _FP8_QUANT_CHUNK_ROWS, n)
        w_fp8[start:end], w_scale[start:end] = fp8_quant_per_row(w[start:end])
    if pad:
        w_fp8[n:], w_scale[n:] = fp8_quant_per_row(w.new_zeros(pad, k))
    return w_fp8, w_scale


def _abs_amax_chunked(w: torch.Tensor) -> torch.Tensor:
    """``w.abs().amax()`` without a full-size ``abs`` copy."""
    amax = w[:_FP8_QUANT_CHUNK_ROWS].abs().amax()
    for start in range(_FP8_QUANT_CHUNK_ROWS, int(w.shape[0]), _FP8_QUANT_CHUNK_ROWS):
        amax = torch.maximum(
            amax, w[start : start + _FP8_QUANT_CHUNK_ROWS].abs().amax()
        )
    return amax


def fp8_per_row_scaled_mm(
    hidden: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_t: torch.Tensor,
) -> torch.Tensor:
    """Compute ``hidden @ w.T`` in per-row FP8 via ``torch._scaled_mm``."""
    h_fp8, h_scale = fp8_quant_per_row(hidden)
    return torch._scaled_mm(
        h_fp8,
        w_fp8.t(),
        scale_a=h_scale,
        scale_b=w_scale_t,
        out_dtype=hidden.dtype,
    )


def _direct_weight_param(lm_head: nn.Module) -> Optional[torch.Tensor]:
    for name, param in lm_head.named_parameters(recurse=False):
        if name == "weight":
            return param
    return None


def prepare_dflash_draft_lm_head(
    lm_head: nn.Module,
    dtype: Optional[str],
    *,
    num_org: int,
    is_quantized: bool = False,
    has_org_vocab: Optional[bool] = None,
) -> Optional[DFlashDraftLmHeadCache]:
    """Prebuild an online-quantized (nvfp4 Marlin W4A16 or fp8) copy of a dense target
    lm_head for DFLASH draft candidate projection, leaving lm_head.weight untouched for
    target verification. Must be called before CUDA graph capture."""
    if dtype not in ("nvfp4", "fp8") or is_quantized:
        return None
    weight = _direct_weight_param(lm_head)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype not in (torch.float16, torch.bfloat16)
        or weight.ndim != 2
    ):
        return None
    k = int(weight.shape[1])
    if k % 16 != 0:
        return None
    if (
        dtype == "fp8"
        and torch.version.hip is not None
        and weight.dtype != torch.bfloat16
    ):
        # hipBLASLt row-wise torch._scaled_mm only returns BF16.
        logger.warning(
            "Ignoring --speculative-dflash-lm-head-dtype=fp8 for a %s lm_head: "
            "ROCm row-wise FP8 GEMM only outputs bfloat16.",
            weight.dtype,
        )
        return None
    global_has_org = (num_org > 0) if has_org_vocab is None else has_org_vocab
    if not global_has_org:
        return None

    # Publish SGLang's derived-weight-cache marker on the target lm_head submodule so
    # WeightUpdater rejects online weight updates uniformly across all TP ranks before
    # mutating target weights (captured draft graphs hold pointers to the copy below).
    lm_head._derived_weight_cache_error = _ONLINE_WEIGHT_UPDATE_ERROR

    if num_org <= 0:
        return None
    w = weight[:num_org].contiguous()
    n = int(w.shape[0])
    if n <= 0:
        return None

    if dtype == "fp8":
        # torch._scaled_mm needs both dims of mat2 (w_fp8.t()) divisible by 16: pad
        # the rows with zeros, as Marlin pads N, and project_dflash_draft_lm_head
        # slices the logits back to num_org.
        w_fp8, w_scale = _fp8_quant_rows_padded(w)
        cache = DFlashDraftLmHeadCache(
            mode="fp8",
            num_org=n,
            hidden_size=k,
            w_fp8=w_fp8,
            w_scale_t=w_scale.t().contiguous(),
        )
        logger.info("DFLASH draft lm_head online quantized to FP8 (%dx%d).", n, k)
        return cache

    from flashinfer import SfLayout, nvfp4_quantize

    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        apply_fp4_marlin_linear,
        prepare_nvfp4_layer_for_marlin,
    )

    w_amax = _abs_amax_chunked(w).float().clamp(min=1e-6)
    w_global_scale = (w_amax / _NVFP4_MAX).reshape(1)
    w_global_scale_inv = (_NVFP4_MAX / w_amax).reshape(1)
    w_q, w_sf = nvfp4_quantize(w, w_global_scale_inv, sfLayout=SfLayout.layout_linear)
    w_sf_fp8 = w_sf.view(torch.float8_e4m3fn).reshape(n, k // 16).contiguous()

    layer = _MarlinNVFP4Layer(
        output_size_per_partition=n,
        input_size_per_partition=k,
        params_dtype=w.dtype,
        weight=w_q.contiguous(),
        weight_scale=w_sf_fp8,
        weight_global_scale=w_global_scale,
    )
    prepare_nvfp4_layer_for_marlin(layer)
    cache = DFlashDraftLmHeadCache(
        mode="nvfp4",
        num_org=n,
        hidden_size=k,
        marlin_weight=layer.weight,
        marlin_weight_scale=layer.weight_scale,
        marlin_weight_global_scale=layer.weight_global_scale,
        marlin_workspace=layer.workspace,
        marlin_apply=apply_fp4_marlin_linear,
    )
    logger.info(
        "DFLASH draft lm_head online quantized to NVFP4 Marlin (%dx%d, %.1f MB).",
        n,
        k,
        (
            layer.weight.numel() * layer.weight.element_size()
            + layer.weight_scale.numel() * layer.weight_scale.element_size()
        )
        / 1e6,
    )
    return cache


def project_dflash_draft_lm_head(
    hidden: torch.Tensor,
    cache: Optional[DFlashDraftLmHeadCache],
    *,
    num_org: int,
) -> Optional[torch.Tensor]:
    """Run the prepared online-quantized DFLASH draft lm_head if compatible, else None."""
    if (
        cache is None
        or not hidden.is_cuda
        or num_org != cache.num_org
        or int(hidden.shape[-1]) != cache.hidden_size
    ):
        return None
    if cache.mode == "nvfp4":
        assert (
            cache.marlin_apply is not None
            and cache.marlin_weight is not None
            and cache.marlin_weight_scale is not None
            and cache.marlin_weight_global_scale is not None
            and cache.marlin_workspace is not None
        )
        return cache.marlin_apply(
            input=hidden.contiguous(),
            weight=cache.marlin_weight,
            weight_scale=cache.marlin_weight_scale,
            weight_global_scale=cache.marlin_weight_global_scale,
            workspace=cache.marlin_workspace,
            size_n=cache.num_org,
            size_k=cache.hidden_size,
            bias=None,
        )
    assert cache.w_fp8 is not None and cache.w_scale_t is not None
    logits = fp8_per_row_scaled_mm(hidden, cache.w_fp8, cache.w_scale_t)
    if int(cache.w_fp8.shape[0]) != cache.num_org:
        # Drop the zero rows padded to a multiple of 16, keeping a dense row stride.
        logits = logits[..., : cache.num_org].contiguous()
    return logits
