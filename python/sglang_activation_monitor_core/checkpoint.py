"""Checkpoint primitives independent of schemas and serving integration."""

import hashlib
import json
from pathlib import Path

import msgspec
import torch
from safetensors.torch import load_file


def config_digest(raw: bytes) -> str:
    # Hash the original JSON, retaining explicit defaults and artifact metadata.
    return hashlib.sha256(
        json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_weights(path: Path, expected_digest: str | None, *, description: str):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if expected_digest and digest != expected_digest.lower():
        raise ValueError(f"{description} weights do not match their SHA-256 digest")
    return load_file(path, device="cpu"), digest


def load_checkpoint(
    path: Path, schema, *, raw: bytes | None = None, description="Monitor"
):
    if raw is None:
        raw = (path / "config.json").read_bytes()
    config = msgspec.json.decode(raw, type=schema)
    weights_path = Path(config.weights)
    if weights_path.is_absolute() or ".." in weights_path.parts:
        raise ValueError(
            f"{description} weights must remain inside the checkpoint directory"
        )
    # Reject manifest traversal, not trusted artifact symlinks (e.g. HF snapshots).
    weights, digest = load_weights(
        path / weights_path, config.weights_sha256, description=description
    )
    return config, weights, config_digest(raw), digest


def validate_tensors(tensors, shapes):
    if tensors.keys() != shapes.keys():
        raise ValueError("Checkpoint tensor names do not match its architecture")
    for name, shape in shapes.items():
        tensor = tensors[name]
        if (
            tensor.shape != shape
            or tensor.dtype != torch.float32
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(
                f"Invalid checkpoint tensor {name!r}; expected float32 {shape}"
            )


def mlp_tensor_shapes(config):
    shapes = {
        "feature.weight": (config.feature_size, config.hidden_size),
        "feature.bias": (config.feature_size,),
        "readout.weight": (len(config.outputs), config.feature_size),
        "readout.bias": (len(config.outputs),),
    }
    if config.normalization is not None:
        shapes["input_norm.weight"] = (config.hidden_size,)
    return shapes


def covariance_tensor_shapes(config):
    shapes = {
        "weight": (2 * config.rank, config.hidden_size),
        "bias": (2 * config.rank,),
        "aggregation.readout": (len(config.outputs), config.rank, config.rank),
        "aggregation.bias": (len(config.outputs),),
    }
    if config.normalization is not None:
        shapes["input_norm.weight"] = (config.hidden_size,)
    return shapes
