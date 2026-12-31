"""Pre-packed per-row FP8 weight expansion and pre-swizzled NVFP4 linear helper."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from typing import Any, Optional, Tuple

import safetensors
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


_W8A8_CORRECTION_QUANTS = frozenset({"fp8", "w8a8_fp8"})


def should_apply_row_fp8_w8a8_corrections(
    precision: Optional[str], quantization: Optional[str]
) -> bool:
    """Whether W8A8 byte-tie corrections apply for this checkpoint and quant mode."""
    return precision == "fp8" and quantization in _W8A8_CORRECTION_QUANTS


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
    """Dequantize one per-output-row E4M3 weight back to BF16."""
    label = name or "<unnamed>"
    if packed.dtype != torch.float8_e4m3fn or packed.ndim != 2:
        raise ValueError(
            f"Invalid per-row FP8 weight for {label}: {packed.dtype} {tuple(packed.shape)}"
        )
    if scale.ndim != 1 or scale.shape[0] != packed.shape[0]:
        raise ValueError(
            f"Invalid row_scale for {label}: expected ({packed.shape[0]},), got {tuple(scale.shape)}"
        )
    if (w8a8_indices is None) != (w8a8_values is None):
        raise ValueError(f"Incomplete w8a8 correction pair for {label}")
    if apply_w8a8_corrections and w8a8_indices is not None and w8a8_values is not None:
        if w8a8_indices.shape != w8a8_values.shape:
            raise ValueError(
                f"Mismatched w8a8 correction shapes for {label}: {tuple(w8a8_indices.shape)} vs {tuple(w8a8_values.shape)}"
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
    prefix: str, entry: dict[str, torch.Tensor], *, apply_w8a8_corrections: bool
) -> Optional[Tuple[str, torch.Tensor]]:
    weight_name = f"{prefix}.weight"
    scale, packed = entry.get("row_scale"), entry.get("weight")
    w8a8_indices, w8a8_values = entry.get("w8a8_indices"), entry.get("w8a8_values")
    if scale is None:
        if w8a8_indices is not None or w8a8_values is not None:
            raise ValueError(
                f"Found w8a8 correction tensors without .row_scale for {prefix!r}"
            )
        return (weight_name, packed) if packed is not None else None
    if packed is None:
        raise ValueError(
            f"Found .row_scale without float8_e4m3fn .weight for {prefix!r}"
        )
    return weight_name, expand_row_scale_weight(
        packed,
        scale,
        w8a8_indices=w8a8_indices,
        w8a8_values=w8a8_values,
        apply_w8a8_corrections=apply_w8a8_corrections,
        name=weight_name,
    )


_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "C64": torch.complex64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    **({"F8_E8M0": torch.float8_e8m0fnu} if hasattr(torch, "float8_e8m0fnu") else {}),
}


def _read_safetensors_tensor_from_file(
    f: Any, path: str, data_base: int, name: str, meta: Mapping[str, Any]
) -> torch.Tensor:
    dtype = _SAFETENSORS_DTYPES.get(meta["dtype"])
    if dtype is None:
        with safetensors.safe_open(path, framework="pt", device="cpu") as sf:
            return sf.get_tensor(name)
    start, end = meta["data_offsets"]
    shape = tuple(meta["shape"])
    if start == end:
        return torch.empty(shape, dtype=dtype)
    f.seek(data_base + start)
    raw = bytearray(f.read(end - start))
    return torch.frombuffer(raw, dtype=dtype).reshape(shape)


def _read_safetensors_tensor_nommap(
    path: str, data_base: int, name: str, meta: Mapping[str, Any]
) -> torch.Tensor:
    with open(path, "rb") as f:
        return _read_safetensors_tensor_from_file(f, path, data_base, name, meta)


def read_safetensors_tensor_names(hf_weights_files: Sequence[str]) -> set[str]:
    """Read only lightweight safetensors JSON headers to inventory all tensor names."""
    names: set[str] = set()
    for st_file in hf_weights_files:
        with open(st_file, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hdr_len).decode("utf-8"))
        names.update(k for k in header if k != "__metadata__")
    return names


def load_safetensors_file_nommap(
    st_file: str,
    is_unused_weight: Optional[Callable[[str], bool]] = None,
) -> dict[str, torch.Tensor]:
    with open(st_file, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        all_names = [k for k in header if k != "__metadata__"]
        kept_names = (
            all_names
            if is_unused_weight is None
            else [k for k in all_names if not is_unused_weight(k)]
        )
        data_base = 8 + hdr_len
        if len(kept_names) == len(all_names) and all(
            header[name]["dtype"] != "F8_E8M0" for name in kept_names
        ):
            f.seek(0)
            try:
                return safetensors.torch.load(f.read())
            except KeyError:
                pass
        return {
            name: _read_safetensors_tensor_from_file(
                f, st_file, data_base, name, header[name]
            )
            for name in kept_names
        }


def row_fp8_safetensors_weights_iterator(
    hf_weights_files: Sequence[str],
    *,
    apply_w8a8_corrections: bool = False,
    disable_mmap: bool = False,
    prefetch_fn: Optional[Callable[[], Any]] = None,
    drop_cache_fn: Optional[Callable[[str], None]] = None,
    is_unused_weight: Optional[Callable[[str], bool]] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Stream safetensors shards, expanding each .row_scale projection locally."""
    prefetch_handle = prefetch_fn() if prefetch_fn is not None else None
    open_handles: dict[str, Any] = {}
    try:
        tensor_index: dict[str, Tuple[str, int, dict[str, Any]]] = {}
        shard_tensors: list[list[str]] = []
        for st_file in hf_weights_files:
            with open(st_file, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            names = sorted(k for k in header if k != "__metadata__")
            shard_tensors.append(names)
            for name in names:
                tensor_index[name] = (st_file, data_base, header[name])

        row_scale_prefixes = {
            n[: -len(ROW_SCALE_SUFFIX)]
            for n in tensor_index
            if n.endswith(ROW_SCALE_SUFFIX)
        }
        for n in tensor_index:
            for suf in (W8A8_INDICES_SUFFIX, W8A8_VALUES_SUFFIX):
                if n.endswith(suf) and n[: -len(suf)] not in row_scale_prefixes:
                    raise ValueError(
                        f"Found w8a8 correction tensors without .row_scale for {n[: -len(suf)]!r}"
                    )
        for prefix in row_scale_prefixes:
            if f"{prefix}.weight" not in tensor_index:
                raise ValueError(
                    f"Found .row_scale without float8_e4m3fn .weight for {prefix!r}"
                )

        aux_suffixes = (ROW_SCALE_SUFFIX, W8A8_INDICES_SUFFIX, W8A8_VALUES_SUFFIX)
        with ExitStack() as stack:

            def _read(name: str) -> torch.Tensor:
                st_file, data_base, meta = tensor_index[name]
                if disable_mmap:
                    return _read_safetensors_tensor_nommap(
                        st_file, data_base, name, meta
                    )
                handle = open_handles.get(st_file)
                if handle is None:
                    handle = stack.enter_context(
                        safetensors.safe_open(st_file, framework="pt", device="cpu")
                    )
                    open_handles[st_file] = handle
                return handle.get_tensor(name)

            for names in shard_tensors:
                for name in names:
                    if name.endswith(aux_suffixes):
                        continue
                    if is_unused_weight is not None and is_unused_weight(name):
                        continue
                    prefix = name[: -len(".weight")] if name.endswith(".weight") else ""
                    if prefix in row_scale_prefixes:
                        idx_k = f"{prefix}{W8A8_INDICES_SUFFIX}"
                        val_k = f"{prefix}{W8A8_VALUES_SUFFIX}"
                        dense = expand_row_scale_weight(
                            _read(name),
                            _read(f"{prefix}{ROW_SCALE_SUFFIX}"),
                            w8a8_indices=(
                                _read(idx_k)
                                if apply_w8a8_corrections and idx_k in tensor_index
                                else None
                            ),
                            w8a8_values=(
                                _read(val_k)
                                if apply_w8a8_corrections and val_k in tensor_index
                                else None
                            ),
                            apply_w8a8_corrections=apply_w8a8_corrections,
                            name=name,
                        )
                        yield name, dense
                    else:
                        yield name, _read(name)
    finally:
        open_handles.clear()
        if prefetch_handle is not None:
            prefetch_handle.stop()
        if drop_cache_fn is not None:
            for st_file in hf_weights_files:
                drop_cache_fn(st_file)


def expand_row_scale_weights(
    weights: Iterable[Tuple[str, torch.Tensor]],
    *,
    apply_w8a8_corrections: bool = False,
    known_tensor_names: Optional[Collection[str]] = None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Stream weights while expanding per-row FP8 projections on completion."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    expanded_prefixes: set[str] = set()
    seen_corr_prefixes: set[str] = set()
    known_names = set(known_tensor_names) if known_tensor_names is not None else None
    suffix_fields = (
        (ROW_SCALE_SUFFIX, "row_scale"),
        (W8A8_INDICES_SUFFIX, "w8a8_indices"),
        (W8A8_VALUES_SUFFIX, "w8a8_values"),
    )

    for name, tensor in weights:
        prefix, field = None, None
        for suf, fld in suffix_fields:
            if name.endswith(suf):
                prefix, field = name[: -len(suf)], fld
                break
        if (
            field is None
            and name.endswith(".weight")
            and tensor.dtype == torch.float8_e4m3fn
        ):
            prefix, field = name[: -len(".weight")], "weight"
        if field is None or prefix is None:
            yield name, tensor
            continue

        if not apply_w8a8_corrections and field in ("w8a8_indices", "w8a8_values"):
            seen_corr_prefixes.add(prefix)
            continue
        if prefix in expanded_prefixes:
            raise ValueError(
                f"Received {name!r} after projection {prefix!r} was already expanded."
            )

        entry = pending.setdefault(prefix, {})
        entry[field] = tensor
        expects_corr = (
            False
            if not apply_w8a8_corrections
            else None
            if known_names is None
            else (
                f"{prefix}{W8A8_INDICES_SUFFIX}" in known_names
                or f"{prefix}{W8A8_VALUES_SUFFIX}" in known_names
            )
        )
        has_corr = "w8a8_indices" in entry and "w8a8_values" in entry
        if (
            "weight" in entry
            and "row_scale" in entry
            and (expects_corr is False or has_corr)
        ):
            emitted = _emit_row_fp8_projection(
                prefix,
                pending.pop(prefix),
                apply_w8a8_corrections=apply_w8a8_corrections,
            )
            expanded_prefixes.add(prefix)
            if emitted is not None:
                yield emitted

    for prefix in sorted(seen_corr_prefixes - expanded_prefixes):
        if prefix not in pending or "row_scale" not in pending[prefix]:
            raise ValueError(
                f"Found w8a8 correction tensors without .row_scale for {prefix!r}"
            )
    for prefix in list(pending):
        emitted = _emit_row_fp8_projection(
            prefix, pending.pop(prefix), apply_w8a8_corrections=apply_w8a8_corrections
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
