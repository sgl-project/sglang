"""Online quantized DFLASH draft projection through the shared target lm_head.

Quantizes a copy of the target lm_head's original-vocab rows once before CUDA graph
capture into NVFP4 (Marlin W4A16, ~0.56 bytes/param) or per-row FP8 (~1 byte/param),
leaving ``lm_head.weight`` untouched in exact precision for target verification.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from torch import nn

logger = logging.getLogger(__name__)

_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_NVFP4_MAX = float(torch.finfo(torch.float8_e4m3fn).max) * 6.0


def _num_org_vocab(lm_head: nn.Module) -> int:
    if getattr(lm_head, "tp_size", 1) == 1:
        org = getattr(lm_head, "org_vocab_size", None)
        return int(org) if org is not None else int(lm_head.weight.shape[0])
    return int(lm_head.shard_indices.num_org_elements)


def _fp8_quant_per_row(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row (dim=-1) symmetric FP8 E4M3 quantization. Returns (fp8, fp32 scale [rows, 1])."""
    amax = x.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp_(min=1e-6)
    scale = amax / _FP8_MAX
    x_fp8 = (x.to(torch.float32) / scale).clamp_(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE)
    return x_fp8, scale


def _is_already_quantized(lm_head: nn.Module) -> bool:
    quant_method = getattr(lm_head, "quant_method", None)
    if quant_method is None:
        return False
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method

    return bool(should_apply_lm_head_quant_method(lm_head, quant_method))


def prepare_dflash_draft_lm_head(
    lm_head: nn.Module, dtype: Optional[str]
) -> Optional[dict]:
    """Prebuild an online-quantized (nvfp4 Marlin W4A16 or fp8) copy of a dense target
    lm_head for DFLASH draft candidate projection, leaving lm_head.weight untouched for
    target verification. Must be called before CUDA graph capture."""
    if dtype not in ("nvfp4", "fp8"):
        return None
    if _is_already_quantized(lm_head):
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dtype not in (torch.float16, torch.bfloat16)
        or weight.ndim != 2
    ):
        return None
    num_org = _num_org_vocab(lm_head)
    w = weight[:num_org].contiguous()
    n, k = int(w.shape[0]), int(w.shape[1])
    if n <= 0 or k % 16 != 0:
        return None
    version = (weight.data_ptr(), getattr(weight, "_version", None))
    existing = getattr(lm_head, "_dflash_draft_lm_head_cache", None)
    if (
        existing is not None
        and existing.get("mode") == dtype
        and existing.get("shape") == (n, k)
        and existing.get("version") == version
    ):
        return existing
    if dtype == "fp8":
        w_fp8, w_scale = _fp8_quant_per_row(w)
        entry = {
            "mode": "fp8",
            "shape": (n, k),
            "version": version,
            "w_fp8": w_fp8,
            "w_scale_t": w_scale.t().contiguous(),
        }
        lm_head._dflash_draft_lm_head_cache = entry
        logger.info("DFLASH draft lm_head online quantized to FP8 (%dx%d).", n, k)
        return entry

    from flashinfer import SfLayout, nvfp4_quantize

    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        apply_fp4_marlin_linear,
        prepare_nvfp4_layer_for_marlin,
    )

    w_amax = w.abs().amax().float().clamp(min=1e-6)
    w_global_scale = (w_amax / _NVFP4_MAX).reshape(1)
    w_global_scale_inv = (_NVFP4_MAX / w_amax).reshape(1)
    w_q, w_sf = nvfp4_quantize(w, w_global_scale_inv, sfLayout=SfLayout.layout_linear)
    w_sf_fp8 = w_sf.view(torch.float8_e4m3fn).reshape(n, k // 16).contiguous()

    layer = nn.Module()
    layer.output_size_per_partition = n
    layer.input_size_per_partition = k
    layer.params_dtype = w.dtype
    layer.weight = nn.Parameter(w_q.contiguous(), requires_grad=False)
    layer.weight_scale = nn.Parameter(w_sf_fp8, requires_grad=False)
    layer.weight_global_scale = nn.Parameter(w_global_scale, requires_grad=False)
    prepare_nvfp4_layer_for_marlin(layer)
    entry = {
        "mode": "nvfp4",
        "shape": (n, k),
        "version": version,
        "layer": layer,
        "apply": apply_fp4_marlin_linear,
    }
    lm_head._dflash_draft_lm_head_cache = entry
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
    return entry


def project_dflash_draft_lm_head(
    hidden: torch.Tensor, lm_head: nn.Module, *, num_org: int
) -> Optional[torch.Tensor]:
    """Run the cached online-quantized DFLASH draft lm_head if prepared, else None."""
    entry = getattr(lm_head, "_dflash_draft_lm_head_cache", None)
    if entry is None or not hidden.is_cuda:
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or entry["shape"] != (num_org, int(weight.shape[-1]))
        or entry.get("version")
        != (weight.data_ptr(), getattr(weight, "_version", None))
    ):
        return None
    if entry["mode"] == "nvfp4":
        layer = entry["layer"]
        return entry["apply"](
            input=hidden.contiguous(),
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=num_org,
            size_k=int(weight.shape[-1]),
            bias=None,
        )
    if entry["mode"] == "fp8":
        h_fp8, h_scale = _fp8_quant_per_row(hidden)
        return torch._scaled_mm(
            h_fp8,
            entry["w_fp8"].t(),
            scale_a=h_scale,
            scale_b=entry["w_scale_t"],
            out_dtype=hidden.dtype,
        )
    return None
