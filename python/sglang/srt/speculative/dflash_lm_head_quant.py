"""Online quantized DFLASH draft projection through the shared target lm_head.

Quantizes a copy of the target lm_head's original-vocab rows once before CUDA graph
capture into NVFP4 (Marlin W4A16, ~0.56 bytes/param) or per-row FP8 (~1 byte/param),
leaving ``lm_head.weight`` untouched in exact precision for target verification. The
NVFP4 copy is built by the shared draft lm_head helpers in ``draft_lm_head_nvfp4``.
After an online weight update, ``refresh_dflash_draft_lm_head`` re-quantizes the copy
in place, so captured draft graphs keep their pointers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Literal, Optional, Tuple

import msgspec
import torch
from torch import nn

from sglang.srt.speculative.draft_lm_head_nvfp4 import (
    derived_weights_region,
    marlin_nvfp4,
)

if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
# Rows per chunk when quantizing the draft lm_head: the extra memory stays near the
# quantized size instead of several full-precision copies of the head.
_FP8_QUANT_CHUNK_ROWS = 8192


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


def fp8_quant_per_row(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row (dim=-1) symmetric FP8 E4M3 quantization. Returns (fp8, fp32 scale [rows, 1])."""
    amax = x.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_(min=1e-6)
    scale = amax / _FP8_MAX
    x_fp8 = (x.to(torch.float32) / scale).clamp_(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
    return x_fp8, scale


def _fp8_quant_rows_into(
    w: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor
) -> None:
    """``fp8_quant_per_row`` of ``w`` written chunk by chunk into ``w_fp8`` [N+pad, K]
    and ``w_scale`` [N+pad, 1], with the pad rows quantized from zeros."""
    n, k = w.shape
    for start in range(0, n, _FP8_QUANT_CHUNK_ROWS):
        end = min(start + _FP8_QUANT_CHUNK_ROWS, n)
        w_fp8[start:end], w_scale[start:end] = fp8_quant_per_row(w[start:end])
    pad = int(w_fp8.shape[0]) - n
    if pad:
        w_fp8[n:], w_scale[n:] = fp8_quant_per_row(w.new_zeros(pad, k))


def _fp8_quant_rows_padded(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``fp8_quant_per_row`` of ``w`` zero-padded to a multiple of 16 rows."""
    n, k = w.shape
    rows = n + (-n % 16)
    w_fp8 = torch.empty(rows, k, dtype=_FP8_DTYPE, device=w.device)
    w_scale = torch.empty(rows, 1, dtype=torch.float32, device=w.device)
    _fp8_quant_rows_into(w, w_fp8, w_scale)
    return w_fp8, w_scale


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
    memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
) -> Optional[DFlashDraftLmHeadCache]:
    """Prebuild an online-quantized (nvfp4 Marlin W4A16 or fp8) copy of a dense target
    lm_head for DFLASH draft candidate projection, leaving lm_head.weight untouched for
    target verification. Must be called before CUDA graph capture. The copy lives in
    the memory saver's weights region, like the other draft copies of target weights."""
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
    if num_org <= 0:
        return None
    w = weight[:num_org]
    n = int(w.shape[0])
    if n <= 0:
        return None
    with derived_weights_region(memory_saver_adapter):
        return _quantize_draft_lm_head(w, dtype)


def _quantize_draft_lm_head(
    w: torch.Tensor, dtype: Literal["fp8", "nvfp4"]
) -> DFlashDraftLmHeadCache:
    n, k = (int(d) for d in w.shape)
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

    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        apply_fp4_marlin_linear,
    )

    layer = marlin_nvfp4(w)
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


@torch.no_grad()
def refresh_dflash_draft_lm_head(
    cache: DFlashDraftLmHeadCache, lm_head: nn.Module
) -> None:
    """Re-quantize ``lm_head``'s current original-vocab rows into ``cache`` in place
    after an online weight update; captured draft graphs keep their pointers."""
    weight = _direct_weight_param(lm_head)
    if weight is None or tuple(weight[: cache.num_org].shape) != (
        cache.num_org,
        cache.hidden_size,
    ):
        raise ValueError(
            "DFLASH draft lm_head refresh needs a "
            f"[{cache.num_org}, {cache.hidden_size}] head, got "
            f"{None if weight is None else tuple(weight.shape)}."
        )
    w = weight[: cache.num_org]
    if cache.mode == "fp8":
        assert cache.w_fp8 is not None and cache.w_scale_t is not None
        _fp8_quant_rows_into(w, cache.w_fp8, cache.w_scale_t.t())
        return
    assert (
        cache.marlin_weight is not None
        and cache.marlin_weight_scale is not None
        and cache.marlin_weight_global_scale is not None
    )
    layer = marlin_nvfp4(w)
    cache.marlin_weight.data.copy_(layer.weight.data)
    cache.marlin_weight_scale.data.copy_(layer.weight_scale.data)
    cache.marlin_weight_global_scale.data.copy_(layer.weight_global_scale.data)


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
