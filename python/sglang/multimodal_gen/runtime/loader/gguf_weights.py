# SPDX-License-Identifier: Apache-2.0
"""Diffusion-specific GGUF tensor layout and iteration."""

from __future__ import annotations

import math
import os
import re
import warnings
from collections import defaultdict
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.utils.gguf_reference import check_gguf_file

if TYPE_CHECKING:
    import gguf
    from gguf import GGMLQuantizationType as WeightType

_GGML_F32, _GGML_F16, _GGML_BF16 = 0, 1, 30
_UNQUANTIZED_TYPES = {_GGML_F32, _GGML_F16, _GGML_BF16}
# SRT has no batched MMQ kernel for I-matrix types and may dequantize them.
_SUPER_BLOCK_DEQUANT_TYPES = {16, 17, 18, 19, 20, 21, 22, 23, 29}
_GGML_SUPER_BLOCK = 256
_SEQUENTIAL_CHILD_WEIGHT = re.compile(r"(.*)\.\d+\.weight")


@dataclass(frozen=True)
class GGUFTensorMeta:
    """Logical and packed layouts read before constructing a DiT."""

    ggml_type: int
    logical_shape: tuple[int, ...]
    stored_shape: tuple[int, ...]
    stored_dtype: torch.dtype
    param_name: str
    dequantize_on_load: bool = False
    # A fused runtime weight whose checkpoint shards use different GGML types
    # (per-tensor "dynamic" quants do this): each shard's metadata in row
    # order. Packed shards are then stored back to back as flat bytes.
    shards: tuple[GGUFTensorMeta, ...] = ()

    @property
    def weight_type(self) -> WeightType:
        from gguf import GGMLQuantizationType as WeightType

        return WeightType(self.ggml_type)

    @property
    def is_quantized(self) -> bool:
        return self.ggml_type not in _UNQUANTIZED_TYPES

    @property
    def is_packed(self) -> bool:
        return self.is_quantized and not self.dequantize_on_load


def _gguf_module() -> Any:
    try:
        import gguf
    except ImportError as exc:
        raise ImportError(
            "Reading a GGUF checkpoint requires the `gguf` package"
        ) from exc
    return gguf


def _open_reader(gguf_file: str) -> gguf.GGUFReader:
    gguf = _gguf_module()
    try:
        reader = gguf.GGUFReader(gguf_file)
    except Exception as exc:
        size = os.path.getsize(gguf_file) if os.path.isfile(gguf_file) else 0
        raise ValueError(
            f"Failed to read GGUF {gguf_file} ({size} bytes). An incomplete or "
            f"corrupt download is the usual cause. Underlying error: {exc}"
        ) from exc
    if reader.byte_order == "S":
        raise ValueError(
            f"GGUF file {gguf_file} uses the opposite byte order from this host"
        )
    return reader


def read_gguf_tensor_meta(gguf_file: str) -> dict[str, GGUFTensorMeta]:
    """Read the exact packed shape required by diffusion parameters."""
    gguf = _gguf_module()
    WeightType = gguf.GGMLQuantizationType
    reader = _open_reader(gguf_file)
    metadata: dict[str, GGUFTensorMeta] = {}
    for tensor in reader.tensors:
        weight_type = WeightType(tensor.tensor_type)
        shape_field = reader.fields.get(f"comfy.gguf.orig_shape.{tensor.name}")
        logical_shape = (
            tuple(int(dim) for dim in shape_field.contents())
            if shape_field is not None
            else tuple(int(dim) for dim in reversed(tensor.shape))
        )
        if math.prod(logical_shape) != tensor.n_elements:
            raise ValueError(
                f"GGUF tensor {tensor.name} declares original shape "
                f"{logical_shape}, which contains {math.prod(logical_shape)} "
                f"elements instead of {tensor.n_elements}"
            )
        is_quantized = int(weight_type) not in _UNQUANTIZED_TYPES
        dequantize_on_load = False
        if is_quantized:
            if len(logical_shape) != 2 or not tensor.name.endswith(".weight"):
                raise ValueError(
                    f"GGUF tensor {tensor.name} is quantized, but diffusion GGUF "
                    "currently supports packed data only for 2D linear .weight "
                    "tensors"
                )
            block_size, type_size = gguf.GGML_QUANT_SIZES[weight_type]
            inner_dim = logical_shape[-1]
            if inner_dim % block_size:
                if shape_field is None:
                    raise ValueError(
                        f"GGUF tensor {tensor.name} has inner dimension {inner_dim}, "
                        f"which is not a multiple of block size {block_size}"
                    )
                dequantize_on_load = True
                stored_shape = logical_shape
            else:
                stored_shape = (
                    *logical_shape[:-1],
                    inner_dim // block_size * type_size,
                )
            if (
                int(weight_type) in _SUPER_BLOCK_DEQUANT_TYPES
                and math.prod(logical_shape) % _GGML_SUPER_BLOCK
            ):
                raise ValueError(
                    f"GGUF tensor {tensor.name} is not aligned to "
                    f"{_GGML_SUPER_BLOCK}-element super blocks"
                )
            stored_dtype = torch.bfloat16 if dequantize_on_load else torch.uint8
        else:
            stored_shape = logical_shape
            stored_dtype = {
                _GGML_F32: torch.float32,
                _GGML_F16: torch.float16,
                _GGML_BF16: torch.bfloat16,
            }[int(weight_type)]

        param_name = (
            f"{tensor.name.removesuffix('.weight')}.qweight"
            if is_quantized and not dequantize_on_load
            else tensor.name
        )
        metadata[tensor.name] = GGUFTensorMeta(
            ggml_type=int(weight_type),
            logical_shape=logical_shape,
            stored_shape=stored_shape,
            stored_dtype=stored_dtype,
            param_name=param_name,
            dequantize_on_load=dequantize_on_load,
        )
    return metadata


def remap_gguf_tensor_meta(
    tensor_meta: dict[str, GGUFTensorMeta],
    name_mapper: Callable[[str], str],
    dequantize_prefixes: tuple[str, ...] = (),
) -> dict[str, GGUFTensorMeta]:
    """Map checkpoint tensor names while retaining raw lookup aliases."""
    remapped: dict[str, GGUFTensorMeta] = {}
    for checkpoint_name, metadata in tensor_meta.items():
        if metadata.is_quantized and checkpoint_name.startswith(dequantize_prefixes):
            metadata = replace(
                metadata,
                stored_shape=metadata.logical_shape,
                stored_dtype=torch.bfloat16,
                param_name=checkpoint_name,
                dequantize_on_load=True,
            )
        parameter_name = name_mapper(checkpoint_name)
        mapped_param_name = (
            f"{parameter_name.removesuffix('.weight')}.qweight"
            if metadata.is_packed
            else parameter_name
        )
        mapped_metadata = replace(metadata, param_name=mapped_param_name)
        for alias in (checkpoint_name, parameter_name):
            previous = remapped.get(alias)
            if previous is not None and previous != mapped_metadata:
                raise ValueError(
                    f"GGUF tensors collide after parameter mapping at {alias!r}"
                )
            remapped[alias] = mapped_metadata
    return remapped


def _tensor_to_torch(tensor, metadata: GGUFTensorMeta) -> torch.Tensor:
    if metadata.dequantize_on_load:
        gguf = _gguf_module()
        value = gguf.dequantize(tensor.data, metadata.weight_type)
        return torch.from_numpy(value.reshape(metadata.logical_shape)).to(
            metadata.stored_dtype
        )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The given NumPy array is not writable",
            category=UserWarning,
        )
        value = torch.from_numpy(tensor.data)
    if metadata.ggml_type == _GGML_BF16:
        return value.view(torch.bfloat16).reshape(metadata.stored_shape).clone()
    value = value.reshape(metadata.stored_shape)
    return value.clone() if not metadata.is_packed else value


def gguf_weights_iterator(
    gguf_file: str,
    tensor_meta: dict[str, GGUFTensorMeta],
    key_filter: Callable[[str], bool] | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield checkpoint tensors under their diffusion parameter names."""
    reader = _open_reader(gguf_file)
    for tensor in reader.tensors:
        if key_filter is not None and not key_filter(tensor.name):
            continue
        metadata = tensor_meta[tensor.name]
        yield metadata.param_name, _tensor_to_torch(tensor, metadata)


WeightIterator = Iterator[tuple[str, torch.Tensor]]
# Rewrites checkpoint tensors into the runtime layout. On a packed GGUF tensor
# it may only select, reorder, or concatenate whole rows: each row holds whole
# quantization blocks, so those are the operations that keep it decodable.
RowConverter = Callable[[WeightIterator, Any], WeightIterator]


@dataclass(frozen=True)
class GGUFRuntimeLayout:
    """Where each tensor of a GGUF file lands in the runtime model.

    ``tensor_meta`` is keyed by runtime names (what quantization lookup asks
    for) and also by checkpoint names; ``shard_plan`` lists checkpoint tensors
    concatenated into one runtime parameter (Z-Image ``w1``/``w3`` -> ``w13``).
    """

    gguf_file: str
    source_meta: dict[str, GGUFTensorMeta]
    tensor_meta: dict[str, GGUFTensorMeta]
    shard_plan: dict[str, tuple[str, int, int]]
    convert: RowConverter | None = None
    convert_context: Any = None


def _converted_tensor_meta(
    source_meta: dict[str, GGUFTensorMeta],
    convert: RowConverter,
    context: Any,
) -> dict[str, GGUFTensorMeta]:
    """Run ``convert`` on meta-device stand-ins to learn the converted layout."""
    converted: dict[str, GGUFTensorMeta] = {}
    for name, metadata in source_meta.items():
        stand_in = torch.empty(
            metadata.stored_shape, dtype=metadata.stored_dtype, device="meta"
        )
        for new_name, tensor in convert(iter([(name, stand_in)]), context):
            shape = tuple(tensor.shape)
            if metadata.is_packed:
                if shape[1:] != metadata.stored_shape[1:]:
                    raise ValueError(
                        f"Converting GGUF tensor {name} to {new_name} changes its "
                        "packed row width; only whole rows can be rearranged"
                    )
                logical_shape = (shape[0], *metadata.logical_shape[1:])
                param_name = f"{new_name.removesuffix('.weight')}.qweight"
            else:
                logical_shape = shape
                param_name = new_name
            converted[new_name] = replace(
                metadata,
                logical_shape=logical_shape,
                stored_shape=shape,
                param_name=param_name,
            )
    return converted


def _map_tensor_meta_to_runtime(
    tensor_meta: dict[str, GGUFTensorMeta], mapping: dict
) -> tuple[dict[str, GGUFTensorMeta], dict[str, tuple[str, int, int]]]:
    """Key GGUF metadata by runtime names; return it with the fused-shard plan."""
    from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

    map_name = get_param_names_mapping(mapping)
    plain, fused = {}, defaultdict(dict)
    for name, metadata in tensor_meta.items():
        target, index, _ = map_name(name)
        if index is None:
            plain[name] = metadata
        else:
            fused[target][index] = (name, metadata)

    layout = remap_gguf_tensor_meta(plain, lambda name: map_name(name)[0])
    shard_plan = {}
    for target, parts in fused.items():
        metas = [parts[i][1] for i in sorted(parts)]
        layout[target] = _fused_tensor_meta(target, metas)
        for index, (name, metadata) in parts.items():
            layout[name] = metadata
            shard_plan[metadata.param_name] = (
                layout[target].param_name,
                index,
                len(parts),
            )
    # A linear wrapped in nn.Sequential(activation, Linear) keeps its weight at
    # "<parent>.1" but is built with the parent's prefix (Qwen-Image img_mod),
    # which is what quantization lookup asks for.
    children = defaultdict(list)
    for key in layout:
        match = _SEQUENTIAL_CHILD_WEIGHT.fullmatch(key)
        if match:
            children[match.group(1)].append(key)
    for parent, keys in children.items():
        if len(keys) == 1 and f"{parent}.weight" not in layout:
            layout[f"{parent}.weight"] = layout[keys[0]]
    return layout, shard_plan


def _fused_tensor_meta(target: str, metas: list[GGUFTensorMeta]) -> GGUFTensorMeta:
    first = metas[0]
    if len({m.logical_shape[1:] for m in metas}) > 1:
        raise ValueError(f"GGUF shards of {target} differ in width")
    logical_shape = (sum(m.logical_shape[0] for m in metas), *first.logical_shape[1:])
    packed_name = f"{target.removesuffix('.weight')}.qweight"
    if len({(m.ggml_type, m.is_packed) for m in metas}) == 1:
        return replace(
            first,
            logical_shape=logical_shape,
            stored_shape=(
                sum(m.stored_shape[0] for m in metas),
                *first.stored_shape[1:],
            ),
            param_name=packed_name if first.is_packed else target,
        )
    if all(m.is_packed for m in metas):
        return replace(
            first,
            logical_shape=logical_shape,
            stored_shape=(sum(math.prod(m.stored_shape) for m in metas),),
            param_name=packed_name,
            shards=tuple(metas),
        )
    # Packed and plain shards cannot share one packed parameter: the fused
    # layer is built unquantized and the shards are decoded on load.
    return replace(
        first,
        ggml_type=_GGML_BF16,
        logical_shape=logical_shape,
        stored_shape=logical_shape,
        stored_dtype=torch.bfloat16,
        param_name=target,
        shards=tuple(metas),
    )


def decode_packed_gguf(tensor: torch.Tensor, metadata: GGUFTensorMeta) -> torch.Tensor:
    """Dequantize a packed (possibly mixed-type) GGUF weight to BF16 on the host."""
    gguf = _gguf_module()
    if not metadata.shards:
        return torch.from_numpy(
            gguf.dequantize(tensor.numpy(), metadata.weight_type)
        ).bfloat16()
    parts, offset = [], 0
    for shard in metadata.shards:
        size = math.prod(shard.stored_shape)
        rows = tensor.reshape(-1)[offset : offset + size].reshape(shard.stored_shape)
        parts.append(decode_packed_gguf(rows, replace(shard, shards=())))
        offset += size
    return torch.cat(parts)


def _fuse_shards(
    parts: list[torch.Tensor], metadata: GGUFTensorMeta | None
) -> torch.Tensor:
    if metadata is not None and metadata.shards:
        return torch.cat([part.reshape(-1) for part in parts])
    return torch.cat(parts)


def build_gguf_runtime_layout(
    gguf_file: str,
    mapping: dict,
    *,
    convert: RowConverter | None = None,
    convert_context: Any = None,
    dequantize_prefixes: tuple[str, ...] = (),
) -> GGUFRuntimeLayout:
    """Plan how a GGUF file's tensors become runtime parameters.

    ``mapping`` is a ``param_names_mapping``; ``convert`` handles layouts a name
    mapping cannot express, such as splitting a fused projection the runtime
    model keeps separate.
    """
    source_meta = read_gguf_tensor_meta(gguf_file)
    if dequantize_prefixes:
        source_meta = {
            name: (
                replace(
                    metadata,
                    stored_shape=metadata.logical_shape,
                    stored_dtype=torch.bfloat16,
                    param_name=name,
                    dequantize_on_load=True,
                )
                if metadata.is_quantized and name.startswith(dequantize_prefixes)
                else metadata
            )
            for name, metadata in source_meta.items()
        }
    converted = (
        _converted_tensor_meta(source_meta, convert, convert_context)
        if convert is not None
        else source_meta
    )
    tensor_meta, shard_plan = _map_tensor_meta_to_runtime(converted, mapping)
    return GGUFRuntimeLayout(
        gguf_file=gguf_file,
        source_meta=source_meta,
        tensor_meta=tensor_meta,
        shard_plan=shard_plan,
        convert=convert,
        convert_context=convert_context,
    )


def gguf_runtime_weights(
    layout: GGUFRuntimeLayout,
    selected_prefixes: set[str],
    key_filter: Callable[[str], bool] | None = None,
) -> WeightIterator:
    """Yield a GGUF file's tensors under runtime parameter names.

    Shards in the plan are concatenated when their fused layer uses the GGUF
    method; a model that built the shards as separate layers (Qwen-Image keeps
    ``add_q/k/v_proj`` apart when quantized) gets them one by one, and the
    generic loader maps them. A packed tensor whose layer was built without
    the GGUF method (a plain ``nn.Linear``, or a layer the model keeps
    unquantized) is decoded to BF16. ``selected_prefixes`` is read lazily,
    after model construction has decided which layers use GGUF.
    """
    reader = _open_reader(layout.gguf_file)
    weights: WeightIterator = (
        (tensor.name, _tensor_to_torch(tensor, layout.source_meta[tensor.name]))
        for tensor in reader.tensors
        if key_filter is None or key_filter(tensor.name)
    )
    if layout.convert is not None:
        weights = layout.convert(weights, layout.convert_context)

    by_param = {m.param_name: m for m in layout.tensor_meta.values()}
    pending: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    for name, tensor in weights:
        name = layout.tensor_meta[name].param_name
        target = layout.shard_plan.get(name)
        if target is not None and target[0].rsplit(".", 1)[0] in selected_prefixes:
            name, index, total = target
            pending[name][index] = tensor
            if len(pending[name]) < total:
                continue
            parts = pending.pop(name)
            tensor = _fuse_shards([parts[i] for i in range(total)], by_param.get(name))
        metadata = by_param.get(name)
        prefix = name.rsplit(".", 1)[0]
        if metadata is not None and metadata.is_packed:
            if prefix not in selected_prefixes:
                name, tensor = f"{prefix}.weight", decode_packed_gguf(tensor, metadata)
        yield name, tensor


def names_gguf_checkpoint(reference: str) -> bool:
    """Recognize an explicit local or Hub GGUF reference without downloading."""
    if not reference:
        return False
    if check_gguf_file(reference):
        return True
    if os.path.exists(reference):
        return False
    if os.path.isabs(reference) or reference.startswith((".", "~")):
        return reference.endswith(".gguf")
    if ":" in reference:
        repo_id, _, quant_type = reference.rpartition(":")
        return repo_id.count("/") == 1 and bool(quant_type)
    return reference.endswith(".gguf") and len(reference.strip("/").split("/")) >= 3


__all__ = [
    "GGUFRuntimeLayout",
    "GGUFTensorMeta",
    "RowConverter",
    "build_gguf_runtime_layout",
    "decode_packed_gguf",
    "gguf_runtime_weights",
    "gguf_weights_iterator",
    "names_gguf_checkpoint",
    "read_gguf_tensor_meta",
    "remap_gguf_tensor_meta",
]
