"""Quantize an Ergo checkpoint's routed experts to MXFP8 or MXFP4.

    python -m sglang.quantize_ergo_checkpoint SOURCE_DIR OUTPUT_DIR --quantization mxfp8

The output declares its quantization in config.json and uses the serving
quantizers for expert weights.

Split a large checkpoint across GPUs with --worker-id / --num-workers; each
worker takes every num_workers-th safetensors file and skips files already
written, so a failed run resumes where it stopped.
"""

import argparse
import json
import os
import re
import shutil
import struct
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import quantize_to_mxfp4

QUANTIZATION_CONFIGS = {
    "mxfp8": {
        "quant_method": "mxfp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [1, 32],
    },
    "mxfp4": {"quant_method": "mxfp4"},
}


def quantize_checkpoint(
    source_dir: Path,
    output_dir: Path,
    quantization: str,
    *,
    worker_id: int = 0,
    num_workers: int = 1,
) -> None:
    if quantization not in QUANTIZATION_CONFIGS:
        raise ValueError(f"Unsupported quantization: {quantization!r}")
    if not 0 <= worker_id < num_workers:
        raise ValueError("Require 0 <= worker_id < num_workers")
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("Source and output checkpoint directories must differ")
    config = json.loads((source_dir / "config.json").read_text())
    if config.get("quantization_config"):
        raise ValueError("Source checkpoint must have unquantized experts")
    config["quantization_config"] = QUANTIZATION_CONFIGS[quantization]
    output_config = output_dir / "config.json"
    if output_config.exists() and json.loads(output_config.read_text()) != config:
        raise ValueError(
            "Output checkpoint configuration does not match this conversion"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    if worker_id == 0:
        _write_metadata(source_dir, output_dir, quantization)
    shard_paths = sorted(source_dir.glob("*.safetensors"))
    for shard_path in shard_paths[worker_id::num_workers]:
        output_path = output_dir / shard_path.name
        if output_path.exists():
            continue
        # Written under a temporary name, so a shard that exists is complete.
        partial_path = output_dir / f".partial-{shard_path.name}"
        with safe_open(shard_path, framework="pt", device="cpu") as shard:
            names = list(shard.keys())
            if not any(_EXPERT_STACK_NAME.fullmatch(name) for name in names):
                shutil.copyfile(shard_path, partial_path)
            else:
                tensors = {}
                for name in names:
                    tensors |= _quantize_tensor(
                        name, shard.get_tensor(name), quantization
                    )
                save_file(tensors, str(partial_path))
        os.replace(partial_path, output_path)
    _write_index(shard_paths, output_dir, worker_id)


def _write_index(shard_paths: list[Path], output_dir: Path, worker_id: int) -> None:
    output_paths = [output_dir / path.name for path in shard_paths]
    if not output_paths or not all(path.exists() for path in output_paths):
        return
    weight_map = {}
    total_size = 0
    for path in output_paths:
        with path.open("rb") as shard:
            header_size = struct.unpack("<Q", shard.read(8))[0]
            header = json.loads(shard.read(header_size))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in weight_map:
                raise ValueError(f"Duplicate tensor {name!r} in output shards")
            weight_map[name] = path.name
            start, end = tensor["data_offsets"]
            total_size += end - start
    index = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    partial_path = output_dir / f".partial-index-{worker_id}.json"
    partial_path.write_text(json.dumps(index, indent=2) + "\n")
    os.replace(partial_path, output_dir / "model.safetensors.index.json")


# `<layer>.feed_forward.up_proj` or `down_proj`, whole or as an expert slab
# `[first:end]`, both [num_experts, in, out].
_EXPERT_STACK_NAME = re.compile(r"(.+\.(?:up_proj|down_proj))(\[\d+:\d+\])?")

# They describe the source release: its upload marker and its S3 location.
_SOURCE_ONLY_FILES = ("commit_success.txt", "model_descriptor.json")


def _quantize_tensor(
    name: str, weight: torch.Tensor, quantization: str
) -> dict[str, torch.Tensor]:
    """Expert weights and UE8M0 scales use [experts, out, packed_in] layout."""
    stack = _EXPERT_STACK_NAME.fullmatch(name)
    if stack is None:
        return {name: weight}
    stack_name, slab = stack.group(1), stack.group(2) or ""
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"Expert stack {name} is {weight.dtype}, expected bf16")
    experts = weight.cuda().transpose(1, 2).contiguous()
    num_experts, num_rows, k = experts.shape
    if quantization == "mxfp8":
        quantized, scale = mxfp8_group_quantize(experts.view(-1, k))
        quantized = quantized.view(num_experts, num_rows, k)
        scale = scale.view(num_experts, num_rows, k // 32)
    else:
        quantized, scale = quantize_to_mxfp4(experts)
    return {
        f"{stack_name}{slab}": quantized.cpu(),
        f"{stack_name}_scale{slab}": scale.cpu(),
    }


def _write_metadata(source_dir: Path, output_dir: Path, quantization: str) -> None:
    for path in source_dir.iterdir():
        if (
            path.suffix == ".safetensors"
            or path.name in _SOURCE_ONLY_FILES
            or path.name == "model.safetensors.index.json"
        ):
            continue
        if path.name == "config.json":
            config = json.loads(path.read_text())
            config["quantization_config"] = QUANTIZATION_CONFIGS[quantization]
            partial_path = output_dir / ".partial-config.json"
            partial_path.write_text(json.dumps(config, indent=2) + "\n")
            os.replace(partial_path, output_dir / path.name)
        elif path.name == "ergo_export_manifest.json":
            manifest = _quantized_manifest(json.loads(path.read_text()), quantization)
            (output_dir / path.name).write_text(json.dumps(manifest, indent=2) + "\n")
        elif path.is_file():
            shutil.copyfile(path, output_dir / path.name)


def _quantized_manifest(manifest: dict, quantization: str) -> dict:
    weight_dtype, elements_per_byte = {"mxfp8": ("F8_E4M3", 1), "mxfp4": ("U8", 2)}[
        quantization
    ]
    entries = []
    for entry in manifest["shards"]:
        stack = _EXPERT_STACK_NAME.fullmatch(entry["tensor"])
        if stack is None:
            entries.append(entry)
            continue
        stack_name, slab = stack.group(1), stack.group(2) or ""
        num_experts, k, num_rows = entry["shape"]
        for tensor, dtype, columns in (
            (f"{stack_name}{slab}", weight_dtype, k // elements_per_byte),
            (f"{stack_name}_scale{slab}", "U8", k // 32),
        ):
            entries.append(
                {
                    "shard": entry["shard"],
                    "tensor": tensor,
                    "dtype": dtype,
                    "shape": [num_experts, num_rows, columns],
                }
            )
    return {**manifest, "quantization": quantization, "shards": entries}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Quantize an Ergo checkpoint's routed experts to MXFP8 or MXFP4."
    )
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--quantization", choices=sorted(QUANTIZATION_CONFIGS), required=True
    )
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    args = parser.parse_args()
    quantize_checkpoint(
        args.source_dir,
        args.output_dir,
        args.quantization,
        worker_id=args.worker_id,
        num_workers=args.num_workers,
    )
