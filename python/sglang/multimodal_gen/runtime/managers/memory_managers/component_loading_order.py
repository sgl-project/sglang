"""Memory-aware ordering for pipeline component weight loads to avoid OOM while loading.

Load the VRAM-intensive components earlier than others

The pipeline owns component selection, path resolution, and actual loading; this
module only ranks already-selected load specs.
"""

import glob
import json
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    component_base_name,
    is_dit_component_name,
    is_image_encoder_component_name,
    is_text_encoder_component_name,
    is_vae_component_name,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class ComponentLoadSpec:
    """One pipeline component that still needs a real weight load."""

    module_name: str
    load_module_name: str
    component_model_path: str
    transformers_or_diffusers: str
    architecture: str | None
    index: int


_WEIGHT_FILE_SUFFIXES = (".bin", ".pt", ".pth")


def _component_variant_priority(component_name: str) -> int:
    _, separator, suffix = component_name.rpartition("_")
    if separator and suffix.isdigit():
        return -int(suffix)
    return 0


def component_load_risk_rank(component_name: str) -> int:
    """Fallback type rank when checkpoint size cannot be inferred."""
    candidate_names = (component_name, component_base_name(component_name))
    if any(is_dit_component_name(name) for name in candidate_names):
        return 0
    if any(is_text_encoder_component_name(name) for name in candidate_names):
        return 1
    if any(is_image_encoder_component_name(name) for name in candidate_names):
        return 2
    if any(is_vae_component_name(name) for name in candidate_names):
        return 3
    return 10


def _safe_file_size(file_path: str) -> int | None:
    try:
        return os.path.getsize(file_path)
    except OSError:
        return None


def _safetensors_payload_size_bytes(file_path: str) -> int | None:
    try:
        with open(file_path, "rb") as f:
            header_size_bytes = f.read(8)
            if len(header_size_bytes) != 8:
                return _safe_file_size(file_path)
            header_size = int.from_bytes(header_size_bytes, "little")
            header = json.loads(f.read(header_size))
    except (OSError, json.JSONDecodeError, ValueError):
        return _safe_file_size(file_path)

    payload_size = 0
    for tensor_name, tensor_info in header.items():
        if tensor_name == "__metadata__":
            continue
        offsets = tensor_info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            return _safe_file_size(file_path)
        payload_size += offsets[1] - offsets[0]
    return payload_size


def _safetensors_files_from_index(component_model_path: str) -> list[str]:
    indexed_files: set[str] = set()
    index_paths = sorted(
        glob.glob(os.path.join(component_model_path, "*.safetensors.index.json"))
    )
    for index_path in index_paths:
        try:
            with open(index_path) as f:
                weight_map = json.load(f).get("weight_map", {})
        except (OSError, json.JSONDecodeError):
            continue
        for shard_name in weight_map.values():
            shard_path = os.path.join(component_model_path, shard_name)
            if os.path.isfile(shard_path):
                indexed_files.add(shard_path)
    return sorted(indexed_files)


def _list_component_safetensors_files(component_model_path: str) -> list[str]:
    if os.path.isfile(component_model_path):
        if component_model_path.endswith(".safetensors"):
            return [component_model_path]
        return []
    if not os.path.isdir(component_model_path):
        return []

    indexed_files = _safetensors_files_from_index(component_model_path)
    if indexed_files:
        return indexed_files
    return sorted(glob.glob(os.path.join(component_model_path, "*.safetensors")))


def infer_component_weight_size_bytes(component_model_path: str) -> int | None:
    """Infer checkpoint payload size from safetensors without materializing tensors."""
    safetensors_files = _list_component_safetensors_files(component_model_path)
    if safetensors_files:
        sizes = [
            size
            for size in (
                _safetensors_payload_size_bytes(file_path)
                for file_path in safetensors_files
            )
            if size is not None
        ]
        return sum(sizes) if sizes else None

    if os.path.isfile(component_model_path):
        if component_model_path.endswith(_WEIGHT_FILE_SUFFIXES):
            return _safe_file_size(component_model_path)
        return None
    if not os.path.isdir(component_model_path):
        return None

    weight_files = []
    for suffix in _WEIGHT_FILE_SUFFIXES:
        weight_files.extend(glob.glob(os.path.join(component_model_path, f"*{suffix}")))
    if not weight_files:
        return None
    sizes = [
        size
        for size in (_safe_file_size(file_path) for file_path in weight_files)
        if size is not None
    ]
    return sum(sizes) if sizes else None


def order_component_load_specs(
    component_specs: list[ComponentLoadSpec],
) -> list[ComponentLoadSpec]:
    # load larger weight payloads before small helpers to reduce startup peak OOMs
    return sorted(
        component_specs,
        key=lambda spec: (
            # 1. model size inferred from checkpoints
            -(infer_component_weight_size_bytes(spec.component_model_path) or 0),
            # 2. infer from component name
            component_load_risk_rank(spec.load_module_name),
            _component_variant_priority(spec.load_module_name),
            spec.index,
        ),
    )


def _resolve_world_sync_group() -> tuple[dist.ProcessGroup | None, int] | None:
    if not (dist.is_available() and dist.is_initialized()):
        return None
    if dist.get_world_size() <= 1:
        return None
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_world_group,
        world_group_is_initialized,
    )

    if world_group_is_initialized():
        world_group = get_world_group()
        return world_group.cpu_group, world_group.ranks[0]
    return None, 0


def _validate_specs_against_order(
    component_specs: list[ComponentLoadSpec],
    canonical_names: list[str],
    *,
    rank: int,
    src: int,
) -> tuple[dict[str, ComponentLoadSpec] | None, str | None]:
    if len(set(canonical_names)) != len(canonical_names):
        return (
            None,
            f"Rank {src} broadcast duplicate component names in load order: {canonical_names}",
        )

    specs_by_name: dict[str, ComponentLoadSpec] = {}
    for spec in component_specs:
        if spec.module_name in specs_by_name:
            return (
                None,
                f"Duplicate component load spec for module {spec.module_name!r} on rank {rank}",
            )
        specs_by_name[spec.module_name] = spec

    canonical_set = set(canonical_names)
    local_set = set(specs_by_name)
    if local_set != canonical_set:
        missing = sorted(canonical_set - local_set)
        extra = sorted(local_set - canonical_set)
        return (
            None,
            "Component load specs mismatch across distributed ranks "
            f"(rank={rank}, src_rank={src}, canonical_order={canonical_names}, "
            f"missing_on_rank={missing}, extra_on_rank={extra})",
        )
    return specs_by_name, None


def sync_component_load_order(
    component_specs: list[ComponentLoadSpec],
) -> list[ComponentLoadSpec]:
    """Align every rank's component load order to rank 0 across distributed ranks."""
    sync_target = _resolve_world_sync_group()
    if sync_target is None:
        return list(component_specs)

    from sglang.multimodal_gen.runtime.distributed.rank_wire import broadcast_values

    group, src = sync_target
    local_names = [spec.module_name for spec in component_specs]
    canonical_names = list(local_names)
    broadcast_values(canonical_names, src=src, group=group)

    rank = dist.get_rank()
    specs_by_name, local_error = _validate_specs_against_order(
        component_specs, canonical_names, rank=rank, src=src
    )
    device = (
        torch.device("cpu")
        if dist.get_backend(group) == "gloo"
        else torch.accelerator.current_accelerator()
    )
    error_flag = torch.tensor(
        [1 if local_error is not None else 0], dtype=torch.int64, device=device
    )
    dist.all_reduce(error_flag, op=dist.ReduceOp.MAX, group=group)
    if local_error is not None:
        raise ValueError(local_error)
    if int(error_flag.item()) != 0:
        raise ValueError(
            "Component load specs mismatch detected on another distributed rank "
            f"(src_rank={src}, canonical_order={canonical_names})"
        )

    assert specs_by_name is not None
    if local_names != canonical_names:
        logger.warning(
            "Local component load order %s on rank %d differed from rank %d "
            "order %s; using rank %d order",
            local_names,
            rank,
            src,
            canonical_names,
            src,
            main_process_only=False,
            local_main_process_only=False,
        )
    return [specs_by_name[name] for name in canonical_names]
