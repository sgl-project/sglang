# SPDX-License-Identifier: Apache-2.0
# Includes weight slicing adapted from Vidu S3 (engine/transformer/models/weights.py).
"""Load Vidu S3 transformer and video VAE checkpoints."""

import json
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping


def load_vidu_s3_vae_weights(teacher: Path, student: Path) -> dict[str, torch.Tensor]:
    """Map the released Wan2.2 encoder and LightVAE EMA decoder onto AutoencoderKLWan."""
    map_key = get_param_names_mapping(
        {
            r"^conv1\.": "quant_conv.",
            r"^conv2\.": "post_quant_conv.",
            r"^(encoder|decoder)\.conv1\.": r"\1.conv_in.",
            r"^(encoder|decoder)\.head\.0\.": r"\1.norm_out.",
            r"^(encoder|decoder)\.head\.2\.": r"\1.conv_out.",
            r"^(encoder|decoder)\.middle\.0\.": r"\1.mid_block.resnets.0.",
            r"^(encoder|decoder)\.middle\.1\.": r"\1.mid_block.attentions.0.",
            r"^(encoder|decoder)\.middle\.2\.": r"\1.mid_block.resnets.1.",
            r"^encoder\.downsamples\.(\d+)\.downsamples\.\d+\.(resample|time_conv)\.": r"encoder.down_blocks.\1.downsampler.\2.",
            r"^decoder\.upsamples\.(\d+)\.upsamples\.\d+\.(resample|time_conv)\.": r"decoder.up_blocks.\1.upsampler.\2.",
            r"^encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.": r"encoder.down_blocks.\1.resnets.\2.",
            r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.": r"decoder.up_blocks.\1.resnets.\2.",
            r"^(.*\.resnets\.\d+)\.shortcut\.": r"\1.conv_shortcut.",
            r"^(.*\.resnets\.\d+)\.residual\.0\.": r"\1.norm1.",
            r"^(.*\.resnets\.\d+)\.residual\.2\.": r"\1.conv1.",
            r"^(.*\.resnets\.\d+)\.residual\.3\.": r"\1.norm2.",
            r"^(.*\.resnets\.\d+)\.residual\.6\.": r"\1.conv2.",
        }
    )
    state = torch.load(teacher, weights_only=True, map_location="cpu", mmap=True)
    weights = {}
    with safe_open(student, framework="pt") as checkpoint:
        for key, tensor in state.items():
            name, _, _ = map_key(key)
            if name == key or name in weights:
                raise ValueError(f"Unexpected or duplicate Vidu S3 VAE key: {key}")
            if key.startswith(("decoder.", "conv2.")):
                tensor = checkpoint.get_tensor(
                    "model_ema." + ("ae.student." + key).replace(".", "")
                )
            weights[name] = tensor
    return weights


def _partition_folder(root: Path, model_variant: str) -> Path:
    tasks = ("avatar", "editing")
    variants = ("mini", "pro")
    choices = [f"{task}-{variant}" for task in tasks for variant in variants]
    if model_variant not in choices:
        raise ValueError(f"--model-variant must be one of {', '.join(choices)}")

    index = json.loads((root / "model_index.json").read_text())
    if index.get("_class_name") != "ViduS3Pipeline":
        raise ValueError(f"{root}: expected a ViduS3Pipeline model index")

    task, variant = model_variant.split("-")
    partition = index.get("models", {}).get(model_variant)
    if not isinstance(partition, dict) or (
        partition.get("task"),
        partition.get("variant"),
    ) != (task, variant):
        raise ValueError(f"{root}: missing or mismatched {model_variant} partition")
    subfolder = partition.get("subfolder")
    if not isinstance(subfolder, str) or not subfolder:
        raise ValueError(f"Missing subfolder for {model_variant}")
    folder = Path(subfolder)
    if folder.is_absolute() or ".." in folder.parts:
        raise ValueError(f"Invalid Vidu S3 model subfolder: {subfolder!r}")
    return folder


@dataclass(frozen=True)
class ViduS3Checkpoint:
    task: str
    variant: str
    backbone: Path
    refiner: Path

    @classmethod
    def from_snapshot(
        cls,
        root: Path,
        model_variant: str,
        *,
        backbone: Path | None = None,
        refiner: Path | None = None,
    ) -> "ViduS3Checkpoint":
        folder = _partition_folder(root, model_variant)
        task, variant = model_variant.split("-")
        backbone = backbone or root / folder / "backbone" / "quantized"
        refiner = refiner or root / "refiner" / task / "quantized"
        _validate_export(backbone, task, variant)
        _validate_export(refiner, task, "refiner")
        return cls(task, variant, backbone, refiner)


def download_vidu_s3_snapshot(
    repo_id: str,
    model_variant: str,
    revision: str | None,
    component_paths: Collection[str],
) -> str:
    """Fetch only the files consumed by this variant at the resolved revision."""
    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        maybe_download_model,
    )

    root = Path(
        maybe_download_model(
            repo_id, revision=revision, allow_patterns=["model_index.json"]
        )
    )
    if root.parent.name == "snapshots":
        revision = root.name  # Keep the index and its shards on the same Hub commit.
    folder = _partition_folder(root, model_variant)
    task = model_variant.split("-")[0]
    exports = []
    if "transformer" not in component_paths:
        exports.append(folder / "backbone/quantized")
    if "transformer_2" not in component_paths:
        exports.append(Path("refiner") / task / "quantized")

    def fetch_missing(files: Iterable[Path]) -> None:
        missing = [str(path) for path in files if not (root / path).is_file()]
        if missing:
            maybe_download_model(repo_id, revision=revision, allow_patterns=missing)
            for path in missing:
                if not (root / path).is_file():
                    raise FileNotFoundError(root / path)

    fetch_missing(directory / "export_manifest.json" for directory in exports)
    files = []
    for directory in exports:
        manifest = json.loads((root / directory / "export_manifest.json").read_text())
        shards = _export_shards(directory, manifest)
        files.append(directory / "config.json")
        files.extend(directory / name for name in shards)
        if shards != ["model.safetensors"]:
            files.append(directory / "model.safetensors.index.json")
    if "vae" not in component_paths:
        files.append(Path("lightvae/decoder.safetensors"))
    if task == "avatar" and "audio_vae" not in component_paths:
        files.extend(
            [Path("audio_vae/config.json"), Path("audio_vae/model.safetensors")]
        )
    fetch_missing(files)
    return str(root)


def _export_shards(directory: Path, manifest: dict) -> list[str]:
    shards = manifest.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"{directory}: empty or invalid export shard list")
    for name in shards:
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not name.endswith(".safetensors")
        ):
            raise ValueError(f"{directory}: invalid shard filename {name!r}")
    return shards


def _validate_export(directory: Path, task: str, kind: str) -> None:
    manifest = json.loads((directory / "export_manifest.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    precision = "w4a8" if kind == "pro" else "int8"

    # Mini exports use gemm_backend. Pro and refiner manifests use precision,
    # while their configs use gemm_backend. Older exports use precision in both.
    def matches_precision(metadata):
        values = [
            metadata[key] for key in ("gemm_backend", "precision") if key in metadata
        ]
        return bool(values) and all(value == precision for value in values)

    if (
        manifest.get("task") != task
        or manifest.get("kind") != kind
        or config.get("task") != task
        or not matches_precision(config)
        or not matches_precision(manifest)
    ):
        raise ValueError(f"{directory}: expected {task} {kind} {precision} weights")

    shards = _export_shards(directory, manifest)
    for name in shards:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)

    index_path = directory / "model.safetensors.index.json"
    if shards == ["model.safetensors"] and not index_path.exists():
        return
    weight_map = json.loads(index_path.read_text()).get("weight_map")
    if not isinstance(weight_map, dict) or set(weight_map.values()) != set(shards):
        raise ValueError(f"{index_path}: weight map disagrees with export shard list")


def resolve_checkpoint(path, subfolder=None):
    root = Path(path) / (subfolder or "")
    index = root / "model.safetensors.index.json"
    return json.loads(
        (root / "config.json").read_text()
    ), index if index.is_file() else root / "model.safetensors"


def load_weights(
    model: nn.Module,
    path: Path,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
    slices: int = 1,
    unused_checkpoint_keys: Collection[str] = (),
) -> None:
    """Read shared tensors or this rank's leading-axis slices; never quantize or repack.

    With ``slices > 1`` a rank reads several consecutive export slices. Column
    slices concatenate along the output dimension; quantized row slices keep
    their slice axis (each has its own scales); BF16 row slices concatenate
    along the input dimension.
    """
    from sglang.multimodal_gen.runtime.models.dits.vidu_s3.quantized import (
        GroupedW4A8Linear,
    )

    expected = model.state_dict()
    rank_keys = {}
    dense_slices = {}
    for prefix, module in model.named_modules():
        for key, layout in getattr(module, "checkpoint_slices", {}).items():
            dense_slices[f"{prefix}.{key}"] = layout
        partition = getattr(module, "tp_partition", None)
        if partition is not None:
            if partition == "row" and getattr(module, "slices", 1) > 1:
                merge = "stack"
            elif partition == "column":
                merge = 1 if isinstance(module, GroupedW4A8Linear) else 0
            else:
                merge = -1
            rank_keys.update(
                (f"{prefix}.{name}", merge)
                for name in module.state_dict()
                if not (partition == "column" and name == "inv_smooth")
            )
    if path.name.endswith(".safetensors.index.json"):
        weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
        shards = {}
        for name, filename in weight_map.items():
            if Path(filename).name != filename:
                raise ValueError(f"Invalid shard filename: {filename!r}")
            shards.setdefault(path.parent / filename, []).append(name)
    else:
        shards = {path: None}
    state = {}
    for filename, names in shards.items():
        with safe_open(str(filename), framework="pt", device="cpu") as source:
            if names is not None and set(source.keys()) != set(names):
                raise ValueError(f"{filename}: shard keys do not match the HF index")
            for name in source.keys() if names is None else names:
                if name not in expected:
                    if name in unused_checkpoint_keys:
                        continue
                    raise ValueError(f"Unexpected weight: {name}")
                target = expected[name]
                view = source.get_slice(name)
                shape = tuple(view.get_shape())
                stored_shape = tuple(target.shape)
                if name in rank_keys:
                    merge = rank_keys[name]
                    local = list(target.shape)
                    if merge == "stack":
                        local = local[1:]
                    elif slices > 1:
                        local[merge] //= slices
                    stored_shape = (tp_size * slices, *local)
                if name in dense_slices:
                    axis, segments, full_width, start = dense_slices[name]
                    stored_shape = list(target.shape)
                    stored_shape[axis] = full_width * segments
                    stored_shape = tuple(stored_shape)
                if shape != stored_shape:
                    raise ValueError(
                        f"{name}: expected stored shape {stored_shape}, got {shape}"
                    )
                if name in rank_keys:
                    if slices == 1:
                        value = view[tp_rank]
                    else:
                        value = view[tp_rank * slices : (tp_rank + 1) * slices]
                        merge = rank_keys[name]
                        if merge != "stack":
                            axis = merge % (value.dim() - 1)
                            value = torch.cat(value.unbind(0), dim=axis).contiguous()
                elif name in dense_slices:
                    local = target.shape[axis] // segments
                    pieces = []
                    for segment in range(segments):
                        offset = segment * full_width + start
                        selection = [slice(None)] * len(shape)
                        selection[axis] = slice(offset, offset + local)
                        pieces.append(view[tuple(selection)])
                    value = (
                        torch.cat(pieces, dim=axis)
                        if segments > 1
                        else pieces[0].contiguous()
                    )
                else:
                    value = source.get_tensor(name)
                if value.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: expected {target.dtype}, got {value.dtype}"
                    )
                state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
