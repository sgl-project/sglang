# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""Utilities for selecting and loading models."""

import bisect
import contextlib
import glob
import json
import os
import posixpath
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from typing import Any, Dict, Type

import torch
from huggingface_hub import (
    constants,
    hf_hub_download,
    model_info,
    parse_local_safetensors_file_metadata,
    parse_safetensors_file_metadata,
    snapshot_download,
)
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from safetensors.torch import load_file as safetensors_load_file
from torch import nn
from torch.nn.utils import parametrize

from sglang.multimodal_gen.runtime.loader.weights.source import (
    filter_duplicate_precision_variant_safetensors,
    is_metadata_only_component,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.weight_snapshot import (
    weight_snapshot,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs

logger = init_logger(__name__)

_DEFAULT_SAFETENSORS_INDEX = "diffusion_pytorch_model.safetensors.index.json"

_QUANTIZED_DTYPES = {
    torch.uint8,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.int8,
}


@contextlib.contextmanager
def set_default_torch_dtype(dtype: torch.dtype):
    """Sets the default torch dtype to the given dtype."""
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


def initialize_model(
    model_cls: type[nn.Module],
    init_params: dict[str, Any],
    dtype: torch.dtype,
    device: torch.device | contextlib.AbstractContextManager | None = None,
) -> nn.Module:
    """Construct a checkpoint-backed module without initializing replaceable weights."""
    with (
        set_default_torch_dtype(dtype),
        skip_init_modules(),
        device if device is not None else contextlib.nullcontext(),
    ):
        return model_cls(**init_params)


def finalize_loaded_model(model: nn.Module) -> nn.Module:
    """Reject unmaterialized state and freeze parameters before inference."""
    for name, tensor in chain(model.named_parameters(), model.named_buffers()):
        if tensor.is_meta:
            raise RuntimeError(f"Unexpected param or buffer {name} on meta device.")
        if isinstance(tensor, nn.Parameter):
            tensor.requires_grad = False
    return model.eval()


def adopt_plain_weight_norm_state(
    module: nn.Module, loaded_names: Iterable[str]
) -> int:
    """Restore folded weights without recomputing their checkpoint values."""
    state_names = set(module.state_dict())
    module_by_name = dict(module.named_modules())
    owners: set[str] = set()
    for name in loaded_names:
        if name == "weight":
            owner_name = ""
        elif name.endswith(".weight"):
            owner_name = name.removesuffix(".weight")
        else:
            continue
        state_prefix = f"{owner_name}." if owner_name else ""
        if {
            f"{state_prefix}parametrizations.weight.original0",
            f"{state_prefix}parametrizations.weight.original1",
        }.issubset(state_names):
            owners.add(owner_name)

    for owner_name in sorted(owners):
        parametrize.remove_parametrizations(
            module_by_name[owner_name], "weight", leave_parametrized=True
        )
    return len(owners)


def load_model_state_dict(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    *,
    strict: bool = True,
    assign: bool = False,
):
    """Restore plain module state, preserving constructor-declared mixed dtypes."""
    adopt_plain_weight_norm_state(model, state_dict)
    if assign:
        target_state = model.state_dict()
        # assignment replaces storage; unlike copy loading it does not cast
        for name, tensor in state_dict.items():
            target = target_state.get(name)
            if target is not None and tensor.dtype != target.dtype:
                state_dict[name] = tensor.to(dtype=target.dtype)
    return model.load_state_dict(state_dict, strict=strict, assign=assign)


def get_param_names_mapping(
    mapping_dict: dict[str, str | tuple[str, int, int]],
    valid_target_names: set[str] | None = None,
) -> Callable[[str], tuple[str, Any, Any]]:
    """
    Creates a mapping function that transforms parameter names using regex patterns.

    Args:
        mapping_dict (Dict[str, str]): Dictionary mapping regex patterns to replacement patterns
        valid_target_names: Keep a valid intermediate mapping when a later
            alias does not exist in the constructed model.

    Returns:
        Callable[[str], str]: A function that maps parameter names from source to target format
    """

    def mapping_fn(name: str) -> tuple[str, Any, Any]:
        # support chained conversions, e.g.:
        # transformer.xxx.lora_down -> xxx.lora_down -> xxx.proj_down
        merge_index = None
        total_split_params = None
        max_steps = max(8, len(mapping_dict) * 2)
        applied_patterns: set[str] = set()
        visited_names: set[str] = {name}
        valid_mapping = None

        for _ in range(max_steps):
            transformed = False
            for pattern, replacement in mapping_dict.items():
                # avoid re-applying the same rule on its own output
                if pattern in applied_patterns:
                    continue
                if re.match(pattern, name) is None:
                    continue

                curr_merge_index = None
                curr_total_split_params = None
                if isinstance(replacement, tuple):
                    curr_merge_index = replacement[1]
                    curr_total_split_params = replacement[2]
                    replacement = replacement[0]

                new_name = re.sub(pattern, replacement, name)

                if new_name != name:
                    if curr_merge_index is not None:
                        merge_index = curr_merge_index
                        total_split_params = curr_total_split_params

                    name = new_name
                    applied_patterns.add(pattern)
                    if valid_target_names is not None and name in valid_target_names:
                        valid_mapping = (name, merge_index, total_split_params)
                    if name in visited_names:
                        transformed = False
                        break
                    visited_names.add(name)
                    transformed = True
                    break

            if not transformed:
                break

        # Prefer the complete mapping. If a later alias does not exist in this
        # model (e.g. INT8 weight_scale -> FP8 weight_scale_inv), retain the
        # last valid intermediate name, including any required QKV merge.
        if (
            name
            and valid_mapping is not None
            and valid_target_names is not None
            and name not in valid_target_names
        ):
            return valid_mapping
        return name, merge_index, total_split_params

    return mapping_fn


def _fuse_tensors(
    target_param_name: str,
    tensors: list[torch.Tensor],
    fused_tensor_factory: (
        Callable[[str, torch.Size, torch.dtype], tuple[torch.Tensor, bool] | None]
        | None
    ),
) -> torch.Tensor:
    """Concatenate the pieces of one parameter along dim 0.

    The factory, when given, provides the destination (a file mapping that
    outlives anonymous memory) and says whether an earlier run already filled
    it -- then the pieces are not even read.
    """
    if any(t.ndim == 0 for t in tensors):
        tensors = [t.reshape(1) if t.ndim == 0 else t for t in tensors]
    if fused_tensor_factory is None or any(t.device.type != "cpu" for t in tensors):
        return torch.cat(tensors, dim=0)
    if (
        len({tuple(t.shape[1:]) for t in tensors}) != 1
        or len({t.dtype for t in tensors}) != 1
    ):
        return torch.cat(tensors, dim=0)
    shape = torch.Size([sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]])
    provided = fused_tensor_factory(target_param_name, shape, tensors[0].dtype)
    if provided is None:
        return torch.cat(tensors, dim=0)
    out, filled = provided
    if not filled:
        torch.cat(tensors, dim=0, out=out)
    return out


def hf_to_custom_state_dict(
    hf_param_sd: dict[str, torch.Tensor] | Iterator[tuple[str, torch.Tensor]],
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    valid_target_names: set[str] | None = None,
    fused_tensor_factory: (
        Callable[[str, torch.Size, torch.dtype], tuple[torch.Tensor, bool] | None]
        | None
    ) = None,
    *,
    strict: bool = False,
    cast: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[str, Any, Any]]]:
    """
    Converts a Hugging Face parameter state dictionary to a custom parameter state dictionary.

    Args:
        hf_param_sd (Dict[str, torch.Tensor]): The Hugging Face parameter state dictionary
        param_names_mapping (Callable[[str], tuple[str, Any, Any]]): A function that maps parameter names from source to target format
        cast (Optional[Callable[[str, torch.Tensor], torch.Tensor]]): Applied to each tensor under its target name as it is read

    Returns:
        custom_param_sd (Dict[str, torch.Tensor]): The custom formatted parameter state dict
        reverse_param_names_mapping (Dict[str, Tuple[str, Any, Any]]): Maps back from custom to hf
    """
    custom_param_sd = {}
    reverse_param_names_mapping = {}
    for target_param_name, full_tensor, reverse_entry in iter_hf_to_custom_state_dict(
        hf_param_sd,
        param_names_mapping,
        valid_target_names=valid_target_names,
        fused_tensor_factory=fused_tensor_factory,
        strict=strict,
        cast=cast,
    ):
        custom_param_sd[target_param_name] = full_tensor
        reverse_param_names_mapping[target_param_name] = reverse_entry
    return custom_param_sd, reverse_param_names_mapping


def iter_hf_to_custom_state_dict(
    hf_param_sd: dict[str, torch.Tensor] | Iterable[tuple[str, torch.Tensor]],
    param_names_mapping: Callable[[str], tuple[str, Any, Any]],
    valid_target_names: set[str] | None = None,
    fused_tensor_factory: (
        Callable[[str, torch.Size, torch.dtype], tuple[torch.Tensor, bool] | None]
        | None
    ) = None,
    *,
    strict: bool = False,
    streaming: bool = False,
    cast: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> Iterator[tuple[str, torch.Tensor, tuple[str, Any, Any]]]:
    """Stream Hugging Face checkpoint entries, fusing split shards as each target completes."""
    to_merge_params: dict[str, dict[int, torch.Tensor]] = defaultdict(dict)
    seen_dtypes: dict[str, torch.dtype] = {}
    if isinstance(hf_param_sd, dict):
        hf_param_sd = hf_param_sd.items()
    for source_param_name, full_tensor in hf_param_sd:
        target_param_name, merge_index, num_params_to_merge = param_names_mapping(
            source_param_name
        )
        if (
            valid_target_names is not None
            and target_param_name != source_param_name
            and source_param_name in valid_target_names
            and target_param_name not in valid_target_names
        ):
            target_param_name = source_param_name
            merge_index = None
            num_params_to_merge = None
        if target_param_name == "" or target_param_name is None:  # type: ignore[comparison-overlap]
            continue
        # Streaming assigns each target immediately. A second write could
        # overwrite an already quantized weight without updating its scales.
        known_target = (
            valid_target_names is None or target_param_name in valid_target_names
        )
        if streaming and not strict and not known_target and merge_index is not None:
            # Extra adapter slices have no destination and may never complete.
            continue
        reject_duplicates = strict or (streaming and known_target)
        if reject_duplicates and target_param_name in seen_dtypes:
            raise ValueError(f"Duplicate checkpoint mapping for {target_param_name!r}")
        if cast is not None:
            full_tensor = cast(target_param_name, full_tensor)
        reverse_entry = (
            source_param_name,
            merge_index,
            num_params_to_merge,
        )
        if merge_index is not None:
            if reject_duplicates and merge_index in to_merge_params[target_param_name]:
                raise ValueError(
                    f"Duplicate checkpoint slice for {target_param_name!r}"
                )
            to_merge_params[target_param_name][merge_index] = full_tensor
            if len(to_merge_params[target_param_name]) == num_params_to_merge:
                # cat at output dim according to the merge_index order
                sorted_tensors = [
                    to_merge_params[target_param_name][i]
                    for i in range(num_params_to_merge)
                ]
                del to_merge_params[target_param_name]
                full_tensor = _fuse_tensors(
                    target_param_name, sorted_tensors, fused_tensor_factory
                )
                del sorted_tensors
            else:
                continue
        existing_dtype = seen_dtypes.get(target_param_name)
        if existing_dtype is not None and existing_dtype != full_tensor.dtype:
            existing_is_quantized = existing_dtype in _QUANTIZED_DTYPES
            current_is_quantized = full_tensor.dtype in _QUANTIZED_DTYPES
            if existing_is_quantized and not current_is_quantized:
                logger.debug(
                    "Keeping quantized duplicate for %s: existing=%s new=%s",
                    target_param_name,
                    existing_dtype,
                    full_tensor.dtype,
                )
                continue
            if current_is_quantized and not existing_is_quantized:
                logger.debug(
                    "Replacing non-quantized duplicate for %s: existing=%s new=%s",
                    target_param_name,
                    existing_dtype,
                    full_tensor.dtype,
                )
        seen_dtypes[target_param_name] = full_tensor.dtype
        yield target_param_name, full_tensor, reverse_entry
    # Unmatched streaming slices were filtered above. Never synthesize a
    # missing parameter in place of a partially supplied model weight.
    if (strict or streaming) and to_merge_params:
        raise ValueError(f"Incomplete checkpoint slices for {sorted(to_merge_params)}")


class skip_init_modules:
    def __enter__(self):
        # Save originals
        self._orig_reset = {}
        for cls in (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding):
            self._orig_reset[cls] = cls.reset_parameters
            cls.reset_parameters = lambda self: None  # skip init
        from transformers.modeling_utils import PreTrainedModel

        self._pretrained_model_cls = PreTrainedModel
        self._orig_post_init = PreTrainedModel.post_init
        PreTrainedModel.post_init = lambda self: None

    def __exit__(self, exc_type, exc_value, traceback):
        # restore originals
        for cls, orig in self._orig_reset.items():
            cls.reset_parameters = orig
        self._pretrained_model_cls.post_init = self._orig_post_init


def _normalize_component_type(module_type: str) -> str:
    """Normalize module types like 'text_encoder_2' -> 'text_encoder'."""
    return re.sub(r"_\d+$", "", module_type)


def text_encoder_index(component_name: str) -> int:
    """
    Map text encoder component names to zero-based indices.

    Examples:
    - text_encoder -> 0
    - text_encoder_2 -> 1
    - text_encoder_3 -> 2
    """
    match = re.search(r"_(\d+)$", component_name)
    if match is None:
        return 0

    suffix_num = int(match.group(1))
    if suffix_num <= 0:
        raise ValueError(
            f"Invalid text encoder component name '{component_name}': "
            "numeric suffix must be >= 1."
        )
    return suffix_num - 1


def _clean_hf_config_inplace(model_config: dict) -> None:
    """Remove common extraneous HF fields if present."""
    for key in (
        "_name_or_path",
        "transformers_version",
        "model_type",
        "tokenizer_class",
        "torch_dtype",
    ):
        model_config.pop(key, None)


def _try_redownload_missing_shards(model_path: str, missing: list[str]) -> bool:
    """Try to re-download missing safetensors shards from HuggingFace Hub.

    Parses the repo_id and revision from the HF cache path structure
    (models--{org}--{repo}/snapshots/{revision}) and calls hf_hub_download
    for each missing shard. Returns True if all shards were recovered.
    """
    try:
        match = re.search(
            r"models--([^/\\]+)--([^/\\]+)[/\\]snapshots[/\\]([^/\\]+)", model_path
        )
        if not match:
            return False

        repo_id = f"{match.group(1)}/{match.group(2)}"
        revision = match.group(3)
        logger.warning(
            "Incomplete checkpoint for %s (revision %.8s) — missing shards: %s. "
            "Attempting auto-repair via HuggingFace Hub...",
            repo_id,
            revision,
            missing,
        )
        for shard in missing:
            hf_hub_download(repo_id=repo_id, filename=shard, revision=revision)
        logger.info("Auto-repair succeeded for %s.", repo_id)
        return True
    except Exception as e:
        logger.warning("Auto-repair failed: %s", e)
        return False


def checkpoint_bytes(model_path: str) -> int:
    """On-disk size of the selected safetensors checkpoint files."""
    if os.path.isfile(model_path):
        return os.path.getsize(model_path)

    paths = sorted(
        glob.glob(os.path.join(str(model_path), "**", "*.safetensors"), recursive=True)
    )
    total = 0
    for path in filter_duplicate_precision_variant_safetensors(paths):
        try:
            total += os.path.getsize(path)
        except OSError:
            continue
    return total


_DIT_SUBFOLDER = "transformer"
_DIT_SINGLE_FILE = "diffusion_pytorch_model.safetensors"
_FLOAT_DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_FLOAT_DTYPES = frozenset(_FLOAT_DTYPE_BYTES)
# FP8 tensors are stored 1 byte per element in safetensors and remain 1 byte
# per element on FP8-capable accelerators (unlike packed int4/fp4/uint8 formats
# whose unpacked device footprint cannot be inferred from headers alone).
_FP8_DTYPE_BYTES = {"F8_E4M3": 1, "F8_E5M2": 1}
_FP8_DTYPES = frozenset(_FP8_DTYPE_BYTES)
_SIZED_DTYPE_BYTES = {**_FLOAT_DTYPE_BYTES, **_FP8_DTYPE_BYTES}
_SIZED_DTYPES = frozenset(_SIZED_DTYPE_BYTES)


class ComponentWeightSize(tuple):
    """(num_params, stored_bytes) tuple with exact FP8 parameter count.

    Subclasses tuple so callers and mocks expecting plain 2-tuples remain
    compatible while memory planners can keep native 1-byte FP8 weights at 1
    byte instead of scaling them by the module's float compute dtype.
    """

    def __new__(
        cls,
        num_params: int,
        stored_bytes: int,
        fp8_params: int = 0,
    ) -> "ComponentWeightSize":
        obj = super().__new__(cls, (num_params, stored_bytes))
        obj.fp8_params = fp8_params
        return obj


# BatchNorm's int64 step counter (the FLUX.2 VAE has one) is not a weight;
# counting its dtype would make the checkpoint look quantized and unsized.
_NON_WEIGHT_BUFFER_SUFFIXES = (".num_batches_tracked",)
_UNSIZED_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".gguf")
VAE_COMPONENT_TYPES = ("vae", "audio_vae", "video_vae")


def _index_shard_names(index_path: str) -> list[str]:
    with open(index_path) as f:
        return sorted(set(json.load(f)["weight_map"].values()))


def _header_parameter_counts(metadata) -> Counter[str]:
    counts: Counter[str] = Counter()
    for name, info in metadata.tensors.items():
        if not name.endswith(_NON_WEIGHT_BUFFER_SUFFIXES):
            counts[info.dtype] += info.parameter_count
    return counts


def _local_dit_parameter_counts(folder: str) -> Counter[str] | None:
    # the same files _list_safetensors_files loads, without its shard repair
    index_path = _select_safetensors_index_file(folder, _DEFAULT_SAFETENSORS_INDEX)
    if index_path is None:
        shards = filter_duplicate_precision_variant_safetensors(
            sorted(glob.glob(os.path.join(folder, "*.safetensors")))
        )
    else:
        shards = [os.path.join(folder, name) for name in _index_shard_names(index_path)]
    if not shards or not all(os.path.isfile(shard) for shard in shards):
        return None
    counts: Counter[str] = Counter()
    for shard in shards:
        counts.update(
            _header_parameter_counts(parse_local_safetensors_file_metadata(shard))
        )
    return counts


def _hub_dit_parameter_counts(
    repo_id: str, folder: str, revision: str | None
) -> Counter[str]:
    try:
        index_path = hf_hub_download(
            repo_id=repo_id,
            filename=f"{folder}/{_DEFAULT_SAFETENSORS_INDEX}",
            revision=revision,
        )
        shards = _index_shard_names(index_path)
    except RemoteEntryNotFoundError:
        shards = [_DIT_SINGLE_FILE]

    def shard_counts(shard: str) -> dict[str, int]:
        return parse_safetensors_file_metadata(
            repo_id=repo_id, filename=f"{folder}/{shard}", revision=revision
        ).parameter_count

    if len(shards) == 1:
        return Counter(shard_counts(shards[0]))

    # Overlap independent Hub range requests, not the checkpoint downloads.

    counts: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for per_dtype in pool.map(shard_counts, shards):
            counts.update(per_dtype)
    return counts


def _dit_parameter_counts(
    model_path: str, folder: str, revision: str | None
) -> Counter[str] | None:
    if os.path.isdir(model_path):
        return _local_dit_parameter_counts(os.path.join(model_path, folder))
    if os.path.exists(model_path) or envs.SGLANG_USE_MODELSCOPE.get():
        # a single-file checkpoint has no transformer folder to size,
        # and ModelScope has no header-only read
        return None
    try:
        snapshot = snapshot_download(
            repo_id=model_path,
            revision=revision,
            allow_patterns=[f"{folder}/*"],
            local_files_only=True,
        )
        counts = _local_dit_parameter_counts(os.path.join(snapshot, folder))
    except LocalEntryNotFoundError:
        counts = None
    if counts is None:
        counts = _hub_dit_parameter_counts(model_path, folder, revision)
    return counts


def dit_parameter_count(
    model_path: str, *, subfolder: str | None, revision: str | None
) -> int | None:
    """Parameter count of a Diffusers transformer, from its safetensors headers.

    None when it cannot be sized without its weights, or is stored quantized.
    """
    folder = f"{subfolder}/{_DIT_SUBFOLDER}" if subfolder else _DIT_SUBFOLDER
    try:
        counts = _dit_parameter_counts(os.path.expanduser(model_path), folder, revision)
    except Exception as exc:
        logger.debug("Could not size the transformer of %s: %s", model_path, exc)
        return None
    if not counts or not counts.keys() <= _FLOAT_DTYPES:
        return None
    return sum(counts.values())


def _component_shards(index, list_files, read_index, select_vae_weight_files):
    """Select each component's serving shards; a partial snapshot is not a size estimate."""
    shards = {}
    for name, spec in index.items():
        if not (
            isinstance(spec, list)
            and len(spec) >= 2
            and isinstance(spec[0], str)
            and isinstance(spec[1], str)
        ):
            continue
        files = list_files(name)
        selected = filter_duplicate_precision_variant_safetensors(
            sorted(f for f in files if f.endswith(".safetensors"))
        )
        index_name = (
            _DEFAULT_SAFETENSORS_INDEX
            if _DEFAULT_SAFETENSORS_INDEX in files
            else _unique_safetensors_index(
                f for f in files if f.endswith(".safetensors.index.json")
            )
        )
        if index_name:
            selected = read_index(f"{name}/{index_name}")
            if not selected or not set(selected).issubset(files):
                raise FileNotFoundError(f"Incomplete shards for {name}")
        else:
            # An interrupted download may contain numbered shards but no index yet.
            families = Counter(
                match.groups()
                for f in selected
                if (match := re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.safetensors", f))
            )
            if any(count != int(total) for (_, total), count in families.items()):
                raise FileNotFoundError(f"Incomplete shards for {name}")
        paths = [f"{name}/{f}" for f in selected]
        if _normalize_component_type(name) in VAE_COMPONENT_TYPES:
            # as the VAE loader does; its selector may pick files below the component
            paths = select_vae_weight_files(name, paths)
        if not paths:
            if any(f.endswith(_UNSIZED_WEIGHT_SUFFIXES) for f in files):
                raise ValueError(f"Cannot size non-safetensors weights for {name}")
            if not is_metadata_only_component(name):
                raise FileNotFoundError(f"No weights available for {name}")
            continue
        shards[name] = paths
    return shards


def _component_sizes(shards, read_headers):
    sizes = {}
    for name, paths in shards.items():
        counts = Counter()
        for header in read_headers(paths):
            counts.update(_header_parameter_counts(header))
        if not counts or not counts.keys() <= _SIZED_DTYPES:
            return None
        num_params = sum(counts.values())
        stored_bytes = sum(n * _SIZED_DTYPE_BYTES[dtype] for dtype, n in counts.items())
        fp8_params = sum(n for dtype, n in counts.items() if dtype in _FP8_DTYPES)
        sizes[name] = (
            ComponentWeightSize(num_params, stored_bytes, fp8_params)
            if fp8_params
            else (num_params, stored_bytes)
        )
    return sizes or None


_MODEL_INDEX_FILENAMES = ("model_index.json", "modular_model_index.json")


def _load_sizing_model_index(path: str) -> dict[str, Any]:
    with open(path) as f:
        index = json.load(f)
    if os.path.basename(path) != "modular_model_index.json":
        return index
    normalized: dict[str, Any] = {}
    for name, spec in index.items():
        if name == "_blocks_class_name":
            continue
        if isinstance(spec, list) and len(spec) == 3 and isinstance(spec[2], dict):
            # Native loaders consume each modular component from its own subfolder.
            if spec[2].get("subfolder", name) != name:
                raise ValueError(
                    f"Modular component {name!r} uses non-matching subfolder "
                    f"{spec[2].get('subfolder')!r}"
                )
            normalized[name] = spec[:2]
        else:
            normalized[name] = spec
    return normalized


def _cached_component_sizes(root, select_vae_weight_files):
    index_path = os.path.join(root, "model_index.json")
    if not os.path.isfile(index_path):
        index_path = os.path.join(root, "modular_model_index.json")
    shards = _component_shards(
        _load_sizing_model_index(index_path),
        lambda name: os.listdir(os.path.join(root, name)),
        lambda path: _index_shard_names(os.path.join(root, path)),
        select_vae_weight_files,
    )
    return _component_sizes(
        shards,
        lambda paths: (
            parse_local_safetensors_file_metadata(os.path.join(root, p)) for p in paths
        ),
    )


def _hub_component_sizes(repo_id, subfolder, revision, select_vae_weight_files):
    # Pin the listing, indexes and header range requests to the same commit;
    # model_info waits forever by default, unlike the downloads and header reads.
    info = model_info(repo_id, revision=revision, timeout=constants.HF_HUB_ETAG_TIMEOUT)
    prefix = f"{subfolder}/" if subfolder else ""
    files = defaultdict(set)
    for sibling in info.siblings:
        if sibling.rfilename.startswith(prefix):
            folder, _, name = sibling.rfilename[len(prefix) :].rpartition("/")
            files[folder].add(name)
    index_name = next(
        (name for name in _MODEL_INDEX_FILENAMES if name in files[""]),
        None,
    )
    if not info.sha or index_name is None:
        return None

    def local_json(path):
        return hf_hub_download(repo_id, f"{prefix}{path}", revision=info.sha)

    def header(path):
        return parse_safetensors_file_metadata(
            repo_id=repo_id, filename=f"{prefix}{path}", revision=info.sha
        )

    shards = _component_shards(
        _load_sizing_model_index(local_json(index_name)),
        files.__getitem__,
        lambda path: _index_shard_names(local_json(path)),
        select_vae_weight_files,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        return _component_sizes(shards, lambda paths: pool.map(header, paths))


def checkpoint_component_sizes(
    model_path: str,
    *,
    subfolder: str | None,
    revision: str | None,
    select_vae_weight_files: Callable[[str, list[str]], list[str]] = (
        lambda component, paths: paths
    ),
) -> dict[str, tuple[int, int]] | None:
    """Count parameters and stored bytes per component without loading weights.

    ``select_vae_weight_files(component, paths)`` is the VAE loader's file
    selection, on paths relative to the partition root.
    """
    try:
        model_path = os.path.expanduser(model_path)
        if os.path.isdir(model_path):
            return _cached_component_sizes(
                os.path.join(model_path, subfolder or ""), select_vae_weight_files
            )
        if os.path.exists(model_path) or envs.SGLANG_USE_MODELSCOPE.get():
            return None
        try:
            # only this partition's index: a cached snapshot that lists other
            # partitions (MiniMax-H3 Ref2VA beside FL2VA) but lacks them would raise
            root = snapshot_download(
                repo_id=model_path,
                revision=revision,
                allow_patterns=[
                    posixpath.join(subfolder or "", name)
                    for name in _MODEL_INDEX_FILENAMES
                ],
                local_files_only=True,
            )
            return _cached_component_sizes(
                os.path.join(root, subfolder or ""), select_vae_weight_files
            )
        except (LocalEntryNotFoundError, FileNotFoundError):
            return _hub_component_sizes(
                model_path, subfolder, revision, select_vae_weight_files
            )
    except Exception as exc:
        logger.debug("Could not size the checkpoint of %s: %s", model_path, exc)
        return None


def checkpoint_component_config(
    model_path: str,
    component_name: str,
    *,
    subfolder: str | None,
    revision: str | None,
) -> dict | None:
    """Read a locally cached component's config.json without network I/O."""
    try:
        model_path = os.path.expanduser(model_path)
        if os.path.isdir(model_path):
            config_path = os.path.join(
                model_path, subfolder or "", component_name, "config.json"
            )
        elif os.path.exists(model_path) or envs.SGLANG_USE_MODELSCOPE.get():
            return None
        else:
            rel_path = posixpath.join(subfolder or "", component_name, "config.json")
            root = snapshot_download(
                repo_id=model_path,
                revision=revision,
                allow_patterns=[rel_path],
                local_files_only=True,
            )
            config_path = os.path.join(
                root, subfolder or "", component_name, "config.json"
            )
        if not os.path.isfile(config_path):
            return None
        with open(config_path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (LocalEntryNotFoundError, FileNotFoundError, OSError, ValueError):
        return None


def keep_checkpoint_mapped(*, weight_bytes: int, component: str) -> bool:
    """Whether a component's weights should stay on their file mapping.

    Judged against the whole deployment rather than the one component: on a
    host that cannot afford copies of everything it is about to serve, every
    byte of anonymous memory a copy takes is a byte the pin budget for the
    stepped components loses. On a host with room, the copy is the faster
    choice -- its pages are resident, where a mapping's first use pays a fault.
    """
    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
        host_copies_are_redundant,
        host_copies_would_not_fit,
        host_memory_available_bytes,
    )

    if host_copies_are_redundant():
        logger.info(
            "%s stays on its checkpoint mapping: host and device share one "
            "memory pool, so a copy would hold the same bytes twice.",
            component,
        )
        return True
    if not host_copies_would_not_fit(weight_bytes):
        return False
    logger.info(
        "%s stays on its checkpoint mapping: the deployment is %.2f GiB of "
        "weights against %.2f GiB of host memory, so copies are host memory "
        "the streamed components need more.",
        component,
        weight_bytes / 1024**3,
        host_memory_available_bytes() / 1024**3,
    )
    return True


def _unique_safetensors_index(paths: Iterable[str]) -> str | None:
    candidates = filter_duplicate_precision_variant_safetensors(sorted(paths))
    return candidates[0] if len(candidates) == 1 else None


def _select_safetensors_index_file(model_path: str, preferred_name: str) -> str | None:
    preferred_path = os.path.join(str(model_path), preferred_name)
    if os.path.exists(preferred_path):
        return preferred_path
    return _unique_safetensors_index(
        glob.iglob(os.path.join(str(model_path), "*.safetensors.index.json"))
    )


def _list_safetensors_files(
    model_path: str,
    *,
    index_file: str = _DEFAULT_SAFETENSORS_INDEX,
    key_filter: Callable[[str], bool] | None = None,
    raw_candidates: bool = False,
) -> list[str]:
    """Resolve the safetensors files to load from a local component path.

    An index is authoritative when present. Otherwise canonical files are
    preferred over precision-suffixed copies. ``raw_candidates`` is reserved
    for model-specific selectors that must choose a precision variant first.
    """
    if os.path.isfile(model_path):
        return [str(model_path)] if str(model_path).endswith(".safetensors") else []

    found = sorted(glob.glob(os.path.join(str(model_path), "*.safetensors")))

    index_path = _select_safetensors_index_file(model_path, index_file)
    if index_path is not None:
        with open(index_path) as f:
            index = json.load(f)
        weight_map = index.get("weight_map", {})
        expected_shards = sorted(set(weight_map.values()))
        found_basenames = {os.path.basename(p) for p in found}
        missing = [s for s in expected_shards if s not in found_basenames]
        if missing:
            repaired = _try_redownload_missing_shards(model_path, missing)
            if repaired:
                found = sorted(
                    glob.glob(os.path.join(str(model_path), "*.safetensors"))
                )
            else:
                raise RuntimeError(
                    f"Checkpoint at '{model_path}' is incomplete — the following "
                    f"shard(s) listed in the index are missing from disk: "
                    f"{missing}. Re-download the checkpoint (e.g. "
                    f"`huggingface-cli download {os.path.basename(model_path)}`)."
                )

        if not raw_candidates:
            selected_shards = {
                shard
                for weight_name, shard in weight_map.items()
                if key_filter is None or key_filter(weight_name)
            }
            return [
                os.path.join(str(model_path), shard)
                for shard in sorted(selected_shards)
            ]

    if raw_candidates:
        return found
    return filter_duplicate_precision_variant_safetensors(found)


def _load_safetensors_file(path: str) -> dict[str, torch.Tensor]:
    """One safetensors file; a read-only mapping where host copies are redundant.

    safetensors maps for torch through a private *writable* mapping, and on a
    shared CPU/GPU pool a device copy from such a mapping copies every page it
    touches into anonymous memory (the driver pins with write intent). A
    read-only mapping copies at full speed and stays page cache.
    """
    from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
        host_copies_are_redundant,
    )

    if host_copies_are_redundant():
        from sglang.multimodal_gen.runtime.loader.readonly_safetensors import (
            load_safetensors_readonly,
        )

        return load_safetensors_readonly(path)
    return safetensors_load_file(path)


BYTES_PER_GB = 1024**3


def get_memory_usage_of_component(module) -> float | None:
    """
    returned value is in GB, rounded to 2 decimal digits
    """
    if not isinstance(module, nn.Module):
        return None
    if hasattr(module, "get_memory_footprint"):
        usage = module.get_memory_footprint() / BYTES_PER_GB
    else:
        # manually
        param_size = sum(p.numel() * p.element_size() for p in module.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in module.buffers())

        total_size_bytes = param_size + buffer_size
        usage = total_size_bytes / (1024**3)

    return round(usage, 2)


def _read_process_mappings() -> tuple[list[int], list[int], list[bool]] | None:
    """Sorted (start, end, is_file_backed) of this process's address space.

    Linux only; returns None where /proc is unavailable, and the caller then
    reports host bytes without splitting file-backed from anonymous.
    """
    try:
        with open("/proc/self/maps") as handle:
            rows = []
            for line in handle:
                fields = line.split(maxsplit=5)
                low, _, high = fields[0].partition("-")
                path = fields[5].strip() if len(fields) > 5 else ""
                # pseudo-paths like [heap] and [stack] are anonymous
                rows.append(
                    (int(low, 16), int(high, 16), bool(path) and path[0] != "[")
                )
    except OSError:
        return None
    rows.sort()
    return [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]


class MappedRegions:
    """Answers whether a tensor's bytes live in a file mapping.

    Built once and reused. The lookup table comes from /proc/self/maps, so
    rebuilding it per tensor would be quadratic over a checkpoint's worth of
    weights -- H3's DiT alone has tens of thousands.

    A snapshot, not a live view: mappings created after construction are
    unknown to it. Callers that need to classify freshly loaded weights should
    build one after loading, which is when the mappings exist.
    """

    def __init__(self) -> None:
        self._maps = _read_process_mappings()

    def holds_pointer(self, pointer: int) -> bool:
        if self._maps is None or pointer == 0:
            return False
        starts, ends, backed = self._maps
        index = bisect.bisect_right(starts, pointer) - 1
        if index < 0 or pointer >= ends[index]:
            return False
        return backed[index]

    def holds(self, tensor: torch.Tensor) -> bool:
        if tensor.device.type != "cpu":
            return False
        try:
            return self.holds_pointer(tensor.untyped_storage().data_ptr())
        except Exception:
            return False


def component_residency_bytes(module) -> Dict[str, int]:
    """Where a component's weights actually sit, in bytes.

    Four buckets, ordered by what the kernel can do with them: device memory,
    pinned host memory (which it cannot reclaim at all), file-backed host
    memory (which it can drop without swapping), and anonymous host memory.

    Two caveats. `host_mapped` counts the size of the file mapping, not the
    pages currently resident in it -- a mapped safetensors file is faulted in
    lazily, so the real footprint is at most this. And pinned is tested first
    because CUDA's host allocator sits behind a named mapping, which the
    file-backed check alone would misread.

    Layerwise-offloaded weights are absent from parameters()/buffers(): the
    module keeps (1,) placeholders while its offload managers own the host
    copy, so those managers are walked too. Sizes are taken from the storage
    and deduped by it, because one flat host buffer backs many logical weights.
    """
    if not isinstance(module, nn.Module):
        return {}

    totals = {"vram": 0, "host_pinned": 0, "host_mapped": 0, "host": 0}
    seen: set[int] = set()
    regions = MappedRegions()

    def is_file_backed(pointer: int) -> bool:
        return regions.holds_pointer(pointer)

    def add(tensor: torch.Tensor) -> None:
        try:
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
        except Exception:
            return
        # a zero pointer is an empty offload placeholder, not a weight
        if pointer == 0 or pointer in seen:
            return
        seen.add(pointer)
        if tensor.device.type != "cpu":
            totals["vram"] += storage.nbytes()
            return
        try:
            pinned = tensor.is_pinned()
        except Exception:
            pinned = False
        if pinned:
            bucket = "host_pinned"
        elif is_file_backed(pointer):
            bucket = "host_mapped"
        else:
            bucket = "host"
        totals[bucket] += storage.nbytes()

    for tensor in module.parameters():
        add(tensor)
    for tensor in module.buffers():
        add(tensor)
    for tensor in (weight_snapshot(module) or {}).values():
        add(tensor)
    for manager in getattr(module, "layerwise_offload_managers", None) or []:
        iter_cpu_weights = getattr(manager, "iter_cpu_weights", None)
        if iter_cpu_weights is None:
            continue
        for _, tensor in iter_cpu_weights():
            add(tensor)

    return totals


def format_component_residency(module) -> str:
    """Name the places a component's weights are, skipping the empty ones.

    A component that streams from the host reports no VRAM at rest, which is
    the point; saying so beats reporting a zero delta that reads as free.
    """
    totals = component_residency_bytes(module)
    # `pinned` and `pageable` are the standard CUDA pair, and naming mmap after
    # the call says what it is: labels a reader has to guess at defeat the point
    # of splitting host bytes in the first place.
    labels = (
        ("vram", "vram"),
        ("host_pinned", "host pinned"),
        ("host_mapped", "host mmap"),
        ("host", "host pageable"),
    )
    parts = [
        f"{label}: {totals[key] / BYTES_PER_GB:.2f} GB"
        for key, label in labels
        if totals.get(key)
    ]
    return ", ".join(parts) if parts else "weights: none"


# component name ->  ComponentLoader class
component_name_to_loader_cls: Dict[str, Type[Any]] = {}
