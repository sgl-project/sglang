"""Pre-packed per-row FP8 weight expansion and pre-swizzled NVFP4 linear helper."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Optional, Tuple

import torch
from torch import nn

from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

try:
    from flashinfer import mm_fp4 as _flashinfer_mm_fp4
except ImportError:
    _flashinfer_mm_fp4 = None

ROW_SCALE_SUFFIX = ".row_scale"
W8A8_INDICES_SUFFIX = ".w8a8_indices"
W8A8_VALUES_SUFFIX = ".w8a8_values"
PREPACKED_NVFP4_SUFFIXES = (
    ".packed_weight",
    ".block_scale",
    ".input_quant",
    ".weight_quant",
)
_UNEXPANDED_SUFFIXES = (
    ROW_SCALE_SUFFIX,
    W8A8_INDICES_SUFFIX,
    W8A8_VALUES_SUFFIX,
    *PREPACKED_NVFP4_SUFFIXES,
)


def _config_value(config: Any, key: str) -> Any:
    if config is None:
        return None
    if isinstance(config, Mapping):
        return config.get(key)
    return vars(config).get(key)


def get_row_fp8_precision(config: Any) -> Optional[str]:
    """Return the declared precision tag ('bf16', 'fp8', 'nvfp4') for checkpoints
    using per-row FP8 weight storage, or None."""
    value = _config_value(config, "ora_precision")
    return value.lower() if isinstance(value, str) else None


def is_row_fp8_checkpoint(config: Any) -> bool:
    """Whether config declares serialized per-row FP8 weights (.row_scale)."""
    return get_row_fp8_precision(config) in ("fp8", "nvfp4")


def resolve_row_fp8_quantization(
    hf_config: Any,
    quantization: Optional[str],
    *,
    is_draft_model: bool = False,
    is_draft_quantization_explicit: bool = False,
) -> Optional[str]:
    """Resolve effective quantization for checkpoints tagged with ora_precision."""
    ora_precision = get_row_fp8_precision(hf_config)
    if ora_precision is None:
        return quantization
    if ora_precision == "fp8":
        if is_draft_model:
            return quantization if is_draft_quantization_explicit else "fp8"
        if quantization is None:
            return "fp8"
    elif ora_precision in ("bf16", "nvfp4"):
        if is_draft_model and not is_draft_quantization_explicit:
            return None
    return quantization


def has_learned_mask_embedding(config: Any) -> bool:
    """Whether a draft checkpoint ships a standalone learned mask_embedding tensor."""
    ora_cfg = _config_value(config, "ora")
    if isinstance(ora_cfg, Mapping) and bool(ora_cfg.get("mask_embedding", False)):
        return True
    dflash_cfg = _config_value(config, "dflash_config")
    return isinstance(dflash_cfg, Mapping) and bool(
        dflash_cfg.get("mask_embedding", False)
    )


def reject_unexpanded_row_fp8_weight(name: str) -> None:
    """Fail loudly if a per-row FP8 scale or prepacked NVFP4 tensor reaches a
    fallback drop path, preventing silent unscaled weight corruption."""
    if name.endswith(_UNEXPANDED_SUFFIXES):
        raise ValueError(
            f"Quantized checkpoint tensor {name!r} was not expanded or bound; "
            "refusing to silently skip scales or packed weights."
        )


def expand_row_scale_weight(
    packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    w8a8_indices: Optional[torch.Tensor] = None,
    w8a8_values: Optional[torch.Tensor] = None,
    apply_w8a8_corrections: bool = False,
    name: str = "",
) -> torch.Tensor:
    """Dequantize one per-output-row E4M3 weight back to BF16.

    every nonzero row has maximum E4M3 magnitude 448, so subsequent per-channel
    FP8 kernels recover the exact E4M3 encoding and row scale after fusion.
    optional sparse w8a8 tie-rounding patches align W8A8 dynamic quantization
    with the checkpoint's target rounding.
    """
    if packed.dtype != torch.float8_e4m3fn or packed.ndim != 2:
        raise ValueError(
            f"Invalid per-row FP8 weight for {name or '<unnamed>'}: "
            f"expected 2D float8_e4m3fn, got {packed.dtype} {tuple(packed.shape)}"
        )
    if scale.ndim != 1 or scale.shape[0] != packed.shape[0]:
        raise ValueError(
            f"Invalid row_scale for {name or '<unnamed>'}: "
            f"expected shape ({packed.shape[0]},), got {tuple(scale.shape)}"
        )
    if (w8a8_indices is None) != (w8a8_values is None):
        raise ValueError(
            f"Incomplete w8a8 correction pair for {name or '<unnamed>'}: "
            "both .w8a8_indices and .w8a8_values are required."
        )
    if apply_w8a8_corrections and w8a8_indices is not None and w8a8_values is not None:
        if w8a8_indices.shape != w8a8_values.shape:
            raise ValueError(
                f"Mismatched w8a8 correction shapes for {name or '<unnamed>'}: "
                f"{tuple(w8a8_indices.shape)} vs {tuple(w8a8_values.shape)}"
            )
        packed = packed.clone()
        packed.view(torch.uint8).view(-1)[w8a8_indices.long()] = w8a8_values

    dense = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    for start in range(0, packed.shape[0], 512):
        end = min(start + 512, packed.shape[0])
        dense[start:end].copy_(
            packed[start:end].float() * scale[start:end, None].float()
        )
    return dense


def _emit_row_fp8_projection(
    prefix: str,
    entry: dict[str, torch.Tensor],
    *,
    apply_w8a8_corrections: bool,
) -> Optional[Tuple[str, torch.Tensor]]:
    weight_name = f"{prefix}.weight"
    scale = entry.get("row_scale")
    packed = entry.get("weight")
    w8a8_indices = entry.get("w8a8_indices")
    w8a8_values = entry.get("w8a8_values")
    if scale is None:
        if w8a8_indices is not None or w8a8_values is not None:
            raise ValueError(
                f"Found w8a8 correction tensors without .row_scale for {prefix!r}"
            )
        if packed is not None:
            return weight_name, packed
        return None
    if packed is None:
        raise ValueError(
            f"Found .row_scale without float8_e4m3fn .weight for {prefix!r}"
        )
    dense = expand_row_scale_weight(
        packed,
        scale,
        w8a8_indices=w8a8_indices,
        w8a8_values=w8a8_values,
        apply_w8a8_corrections=apply_w8a8_corrections,
        name=weight_name,
    )
    return weight_name, dense


def expand_row_scale_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    apply_w8a8_corrections: bool = False,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Stream checkpoint weights while expanding per-row FP8 projections.

    Non-FP8 tensors stream immediately without buffering. Per-row FP8 entries
    are grouped by projection prefix and expanded/released as soon as each
    projection group completes (both eagerly when all parts arrive and on
    prefix transitions in sorted shard streams), keeping peak host memory
    bounded even with ``--weight-loader-disable-mmap``.
    """
    pending: dict[str, dict[str, torch.Tensor]] = {}
    expanded_prefixes: set[str] = set()
    active_prefix: Optional[str] = None

    def _is_ready(entry: dict[str, torch.Tensor]) -> bool:
        if "weight" not in entry or "row_scale" not in entry:
            return False
        if not apply_w8a8_corrections:
            return True
        return ("w8a8_indices" in entry) == ("w8a8_values" in entry)

    for name, tensor in weights:
        if name.endswith(ROW_SCALE_SUFFIX):
            prefix, field = name[: -len(ROW_SCALE_SUFFIX)], "row_scale"
        elif name.endswith(W8A8_INDICES_SUFFIX):
            prefix, field = name[: -len(W8A8_INDICES_SUFFIX)], "w8a8_indices"
        elif name.endswith(W8A8_VALUES_SUFFIX):
            prefix, field = name[: -len(W8A8_VALUES_SUFFIX)], "w8a8_values"
        elif name.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn:
            prefix, field = name[: -len(".weight")], "weight"
        else:
            prefix, field = None, None

        if (
            active_prefix is not None
            and prefix != active_prefix
            and active_prefix in pending
            and _is_ready(pending[active_prefix])
        ):
            entry = pending.pop(active_prefix)
            expanded_prefixes.add(active_prefix)
            emitted = _emit_row_fp8_projection(
                active_prefix, entry, apply_w8a8_corrections=apply_w8a8_corrections
            )
            if emitted is not None:
                yield emitted

        if field is None:
            active_prefix = None
            yield name, tensor
            continue

        assert prefix is not None
        if prefix in expanded_prefixes:
            if not apply_w8a8_corrections and field in ("w8a8_indices", "w8a8_values"):
                continue
            raise ValueError(
                f"Received {name!r} after projection {prefix!r} was already expanded."
            )

        entry = pending.setdefault(prefix, {})
        entry[field] = tensor
        active_prefix = prefix

        eager_complete = (
            "weight" in entry
            and "row_scale" in entry
            and (
                not apply_w8a8_corrections
                or ("w8a8_indices" in entry and "w8a8_values" in entry)
            )
        )
        if eager_complete:
            pending.pop(prefix)
            expanded_prefixes.add(prefix)
            active_prefix = None
            emitted = _emit_row_fp8_projection(
                prefix, entry, apply_w8a8_corrections=apply_w8a8_corrections
            )
            if emitted is not None:
                yield emitted

    for prefix in list(pending):
        entry = pending.pop(prefix)
        emitted = _emit_row_fp8_projection(
            prefix, entry, apply_w8a8_corrections=apply_w8a8_corrections
        )
        if emitted is not None:
            yield emitted


class PrepackedNvFp4Linear(nn.Module):
    """Single-rank W4A4 NVFP4 linear for pre-swizzled FlashInfer checkpoints.

    matches SGLang's parallel-linear ``(output, None)`` return convention so
    draft MLP modules can swap it in directly at load time.
    """

    def __init__(
        self,
        packed_weight: torch.Tensor,
        block_scale: torch.Tensor,
        input_quant: torch.Tensor,
        weight_quant: torch.Tensor,
    ) -> None:
        super().__init__()
        if packed_weight.dtype != torch.uint8 or packed_weight.ndim != 2:
            raise ValueError(
                "PrepackedNvFp4Linear expects 2D uint8 packed_weight, got "
                f"{packed_weight.dtype} {tuple(packed_weight.shape)}"
            )
        out_features, packed_in = packed_weight.shape
        if packed_in % 8 != 0:
            raise ValueError(
                f"PrepackedNvFp4Linear expects packed input width divisible by 8, got {packed_in}"
            )
        expected_scales = (out_features, packed_in // 8)
        reshaped_scales = block_scale.view(torch.uint8).reshape(expected_scales)
        input_quant_f32 = input_quant.reshape(1).float().contiguous()
        weight_quant_f32 = weight_quant.reshape(1).float().contiguous()
        alpha = (input_quant_f32 * weight_quant_f32).reciprocal().contiguous()

        self.out_features = out_features
        self.in_features = packed_in * 2
        self.register_buffer("packed_weight", packed_weight.contiguous())
        self.register_buffer("block_scale", reshaped_scales.contiguous())
        self.register_buffer("input_quant", input_quant_f32)
        self.register_buffer("alpha", alpha)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        if fp4_quantize is None or _flashinfer_mm_fp4 is None:
            raise RuntimeError(
                "PrepackedNvFp4Linear requires flashinfer fp4_quantize and mm_fp4 "
                "on Blackwell GPUs."
            )
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        activations, scales = fp4_quantize(
            rows, self.input_quant, sf_vec_size=16, is_sf_swizzled_layout=True
        )
        out = _flashinfer_mm_fp4(
            activations,
            self.packed_weight.T,
            scales,
            self.block_scale.T,
            self.alpha,
            torch.bfloat16,
            backend="cutlass",
        )
        return out.reshape(*x.shape[:-1], self.out_features), None
