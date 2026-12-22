#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export the YuE2 INT8 H128/block128 AR delta checkpoint.

Produces a Hugging Face-friendly delta repository:

  ar_int8.safetensors
  quant_config.json
  config.json
  qwen.tiktoken

The bf16 base model supplies all non-quantized tensors.  NAR/VAE are not
modified.  A loader for this delta format is a separate change; the current
serving INT8 path quantizes on load.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2.int8_h128 import _quantize_weight, hadamard

MODULES = {
    "q": lambda layer: layer.self_attn.q_proj,
    "k": lambda layer: layer.self_attn.k_proj,
    "v": lambda layer: layer.self_attn.v_proj,
    "o": lambda layer: layer.self_attn.o_proj,
    "gate": lambda layer: layer.mlp.gate_proj,
    "up": lambda layer: layer.mlp.up_proj,
    "down": lambda layer: layer.mlp.down_proj,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir", default=str(Path.home() / "models/YuE2-3B")
    )
    parser.add_argument(
        "--out", default=str(Path.home() / "models/YuE2-3B-int8-h128")
    )
    parser.add_argument("--keep-bf16", default="*.v,17.down,9.down,16.down")
    parser.add_argument("--lm-head", choices=("bf16", "int8"), default="bf16")
    args = parser.parse_args()

    keep = {x.strip() for x in args.keep_bf16.split(",") if x.strip()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runtime = Yue2Runtime.from_paths(
        args.model_dir,
        str(Path.home() / "models/YuE2-Vae"),
        torch.device("cuda:0"),
    )
    model = runtime.model
    h = hadamard(128, next(model.parameters()).device)
    tensors = {}
    manifest = []

    for layer_idx, layer in enumerate(model.model.layers):
        for alias, get in MODULES.items():
            key = f"{layer_idx}.{alias}"
            if key in keep or f"*.{alias}" in keep or alias in keep:
                continue
            module = get(layer)
            q, s = _quantize_weight(module.weight.detach(), h)
            prefix = f"model.layers.{layer_idx}"
            if alias in {"q", "k", "v", "o"}:
                prefix += f".self_attn.{alias}_proj"
            else:
                prefix += f".mlp.{alias}_proj"
            tensors[prefix + ".weight_int8"] = q.cpu()
            tensors[prefix + ".weight_scale"] = s.cpu()
            manifest.append({"tensor": prefix, "module": key})

    if args.lm_head == "int8":
        q, s = _quantize_weight(model.lm_head.weight.detach(), h)
        tensors["lm_head.weight_int8"] = q.cpu()
        tensors["lm_head.weight_scale"] = s.cpu()
        manifest.append({"tensor": "lm_head", "module": "lm_head"})

    save_file(tensors, str(out / "ar_int8.safetensors"))

    for name in (
        "config.json",
        "modeling_yue2.py",
        "generation_config.json",
        "yue2_generation_config.json",
        "weights_manifest.json",
        "qwen.tiktoken",
    ):
        source = Path(args.model_dir) / name
        if source.exists():
            shutil.copy2(source, out / name)

    config = {
        "format": "yue2-int8-h128-v1",
        "base_model": str(args.model_dir),
        "source_model": str(args.model_dir),
        "quant_method": "int8_weight_activation",
        "activation": "int8",
        "weight_scale": "per_output_row",
        "activation_scale": "per_token_per_128_channel_block",
        "hadamard": {"block_size": 128, "layout": "sylvester_normalized"},
        "scope": "ar_linears_only",
        "lm_head": args.lm_head,
        "keep_bf16": sorted(keep),
        "prefill": "bf16",
        "nar": "unchanged",
        "vae": "unchanged_fp32",
        "tensors": manifest,
    }
    (out / "quant_config.json").write_text(json.dumps(config, indent=2))
    digest = hashlib.sha256((out / "ar_int8.safetensors").read_bytes()).hexdigest()
    (out / "ar_int8.safetensors.sha256").write_text(digest + "\n")
    print(f"wrote {out}")
    print("tensors", len(tensors), "quant_modules", len(manifest))
    print("sha256", digest)


if __name__ == "__main__":
    main()
