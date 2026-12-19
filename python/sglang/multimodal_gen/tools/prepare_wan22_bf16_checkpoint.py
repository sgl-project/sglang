# SPDX-License-Identifier: Apache-2.0
"""Store Wan2.2 A14B linear weights in BF16 and retain the other FP32 tensors."""

import argparse
import json
import re
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

EXPERTS = ("transformer", "transformer_2")
# SGLang selects the pipeline and sampling defaults from the model path name.
# A local directory without this name resolves to a different Wan config.
REGISTERED_NAME = "Wan2.2-T2V-A14B-Diffusers"
WEIGHT_INDEX = "diffusion_pytorch_model.safetensors.index.json"
A14B_CONFIG = {
    "_class_name": "WanTransformer3DModel",
    "attention_head_dim": 128,
    "ffn_dim": 13824,
    "in_channels": 16,
    "num_attention_heads": 40,
    "num_layers": 40,
    "out_channels": 16,
}
LINEAR_WEIGHT = re.compile(
    r"(?:blocks\.\d+\.(?:attn[12]\.to_(?:q|k|v|out\.0)|ffn\.net\.(?:0\.proj|2))"
    r"|condition_embedder\.(?:(?:text|time)_embedder\.linear_[12]|time_proj)"
    r"|proj_out)\.weight"
)


def convert_expert(source: Path, output: Path) -> dict[str, int]:
    output.mkdir()
    config = json.loads((source / "config.json").read_text())
    if any(config.get(name) != value for name, value in A14B_CONFIG.items()):
        raise ValueError(f"Unsupported expert architecture: {source}")
    index_path = source / WEIGHT_INDEX
    index = json.loads(index_path.read_text())
    shard_names = sorted(set(index["weight_map"].values()))
    if not shard_names or any(
        Path(shard).name != shard or not shard.endswith(".safetensors")
        for shard in shard_names
    ):
        raise ValueError(f"Invalid shard filenames in {index_path}")
    tensor_bytes = {"bf16": 0, "fp32": 0}
    for shard in shard_names:
        expected = {
            name for name, location in index["weight_map"].items() if location == shard
        }
        with safe_open(source / shard, framework="pt", device="cpu") as checkpoint:
            if set(checkpoint.keys()) != expected:
                raise ValueError(
                    f"Checkpoint index differs from the contents of {shard}"
                )
            metadata = checkpoint.metadata()
            weights = {}
            for name in checkpoint.keys():
                tensor = checkpoint.get_tensor(name)
                if tensor.dtype != torch.float32:
                    raise ValueError(
                        f"Unexpected dtype {tensor.dtype} in {shard}: {name}"
                    )
                # The native DiT initializes its linear weights in BF16.
                # Preserve FP32 normalization parameters and modulation tables.
                if LINEAR_WEIGHT.fullmatch(name):
                    if tensor.ndim != 2:
                        raise ValueError(
                            f"Unexpected linear weight shape in {shard}: {name}"
                        )
                    tensor = tensor.to(torch.bfloat16)
                weights[name] = tensor
                dtype = "bf16" if tensor.dtype == torch.bfloat16 else "fp32"
                tensor_bytes[dtype] += tensor.numel() * tensor.element_size()
        save_file(weights, output / shard, metadata=metadata)
        print(f"{source.name}/{shard}", flush=True)

    for path in source.iterdir():
        if path.name != WEIGHT_INDEX and path.name not in shard_names:
            (output / path.name).symlink_to(path)

    index.setdefault("metadata", {})["total_size"] = sum(tensor_bytes.values())
    (output / WEIGHT_INDEX).write_text(json.dumps(index, indent=2) + "\n")
    return tensor_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.absolute()
    index = json.loads((source / "model_index.json").read_text())
    if index.get("_class_name") != "WanPipeline" or any(
        index.get(expert, [None, None])[1] != "WanTransformer3DModel"
        for expert in EXPERTS
    ):
        raise SystemExit("Expected an official Wan2.2 T2V A14B Diffusers snapshot")
    if output.exists() or output.is_symlink():
        raise SystemExit(f"Output already exists: {output}")
    if output.resolve().is_relative_to(source):
        raise SystemExit("Output must be outside the source snapshot")
    if REGISTERED_NAME.lower() not in output.name.lower():
        raise SystemExit(
            f"Output directory name must contain {REGISTERED_NAME!r}, for example "
            f"{output.with_name(REGISTERED_NAME + '-bf16')}. SGLang selects the "
            "Wan2.2 T2V A14B configuration from the model path name."
        )

    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        staged.mkdir()
        for path in source.iterdir():
            if path.name not in EXPERTS:
                (staged / path.name).symlink_to(path)
        tensor_bytes = {
            expert: convert_expert(source / expert, staged / expert)
            for expert in EXPERTS
        }
        staged.rename(output)
    print(json.dumps({"output": str(output), "tensor_bytes": tensor_bytes}, indent=2))


if __name__ == "__main__":
    main()
