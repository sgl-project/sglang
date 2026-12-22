#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layer-wise INT8 sensitivity calibration for YuE2 AR.

For each AR linear (layer x {q,k,v,o,gate,up,down}) we capture the real
activation on the YuE examples, apply the H128 + block128 int8 quantization,
and report the linear-output relative L2 error.  The worst modules are
candidates for staying bf16 (`SGLANG_YUE2_INT8_KEEP_BF16`).

This does not run the full model for every candidate; it is the first-pass
sensitivity ranking.  Validate the selected keep-list with the token/audio
quality gates afterwards.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.srt.models.yue2.int8_h128 import hadamard, _rotate
from sglang.srt.model_loader.yue2_loader import Yue2Runtime
from sglang.srt.models.yue2.generation import generate_codec_tokens
from sglang.srt.models.yue2.protocol import (
    CODEC_OFFSET,
    MUSIC_END,
    SongRequest,
    token_prefixes,
)


def make_examples(runtime, examples_dir: Path, max_tokens: int):
    song_json = json.loads((examples_dir / "song.json").read_text())
    requests = [
        (
            "song",
            SongRequest(
                style=song_json["style"],
                lyrics=song_json["lyrics"],
                cot="full",
                seed=831001,
            ),
            None,
        ),
        (
            "melody",
            SongRequest(
                style=song_json["style"],
                lyrics=song_json["lyrics"],
                cot="melody",
                seed=831001,
                abc=(examples_dir / "melody.abc").read_text(),
            ),
            "melody",
        ),
        (
            "score",
            SongRequest(
                style=song_json["style"],
                lyrics=song_json["lyrics"],
                cot="full",
                seed=831001,
                abc=(examples_dir / "score.abc").read_text(),
            ),
            "score",
        ),
    ]
    # Reuse the cached real song codec; generate the other two only once.
    cached = Path("/tmp/opencode/yue2/probes/codec_41s.json")
    examples = []
    for name, request, _kind in requests:
        if name == "song" and cached.exists():
            data = json.loads(cached.read_text())
            prefix, codec = data["prefix"], data["codec"][:max_tokens]
        else:
            result = generate_codec_tokens(
                runtime,
                request,
                abc_max_tokens=64,
                semantic_max_tokens=max_tokens,
                use_cuda_graph=False,
            )
            prefix, codec = result.prefix, result.codec_ids
        ids = list(prefix) + [int(x) + CODEC_OFFSET for x in codec] + [MUSIC_END]
        examples.append((name, ids))
    return examples


# Module aliases and their output width.
MODULES = {
    "q": lambda layer: layer.self_attn.q_proj,
    "k": lambda layer: layer.self_attn.k_proj,
    "v": lambda layer: layer.self_attn.v_proj,
    "o": lambda layer: layer.self_attn.o_proj,
    "gate": lambda layer: layer.mlp.gate_proj,
    "up": lambda layer: layer.mlp.up_proj,
    "down": lambda layer: layer.mlp.down_proj,
}


def quant_error(x: torch.Tensor, weight: torch.Tensor, h: torch.Tensor) -> float:
    x = x.reshape(-1, x.shape[-1]).float()
    w = weight.float()
    # H128 is applied to the last dimension for both the activation and weight.
    xr = _rotate(x, h)
    wr = _rotate(w, h)
    ref = x.float() @ w.T
    xb = xr.view(x.shape[0], -1, h.shape[0])
    xs = xb.abs().amax(2, keepdim=True).clamp_min(1e-8) / 127.0
    xq = torch.round(xb / xs).clamp(-127, 127) * xs
    ws = wr.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127.0
    wq = torch.round(wr / ws).clamp(-127, 127) * ws
    out = xq.view(x.shape[0], -1) @ wq.T
    return float((out - ref).norm() / (ref.norm() + 1e-9))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--examples-dir",
        default=str(Path.home() / "workspace/Github/YuE/examples"),
    )
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--out", default="/tmp/opencode/yue2/probes/int8_layer_sensitivity.json")
    parser.add_argument("--keep", type=int, default=16, help="number of worst modules to keep bf16")
    args = parser.parse_args()

    runtime = Yue2Runtime.from_paths(
        str(Path.home() / "models/YuE2-3B"),
        str(Path.home() / "models/YuE2-Vae"),
        torch.device("cuda:0"),
    )
    model = runtime.model
    examples = make_examples(runtime, Path(args.examples_dir), args.tokens)
    print("examples", [(name, len(ids)) for name, ids in examples], flush=True)

    store = {}
    with torch.inference_mode():
        for name, ids in examples:
            current = {}
            handles = []
            for layer_idx, layer in enumerate(model.model.layers):
                for alias, get in MODULES.items():
                    module = get(layer)
                    key = (layer_idx, alias)

                    def hook(_module, inputs, key=key, current=current):
                        current.setdefault(key, []).append(inputs[0].detach())

                    handles.append(module.register_forward_pre_hook(hook))
            model(torch.tensor([ids], device="cuda"), use_cache=False)
            for handle in handles:
                handle.remove()
            for key, values in current.items():
                store.setdefault(key, []).extend(values)
            print("captured", name, flush=True)

    h = hadamard(128, torch.device("cuda:0"))
    rows = []
    for layer_idx in range(len(model.model.layers)):
        for alias, get in MODULES.items():
            key = (layer_idx, alias)
            xs = store.get(key, [])
            if not xs:
                continue
            weight = get(model.model.layers[layer_idx]).weight
            errs = [quant_error(x, weight, h) for x in xs]
            rows.append(
                {
                    "layer": layer_idx,
                    "module": alias,
                    "error_mean": float(sum(errs) / len(errs)),
                    "error_max": float(max(errs)),
                }
            )
    rows.sort(key=lambda row: row["error_mean"], reverse=True)
    for row in rows[:20]:
        print(
            f"L{row['layer']:02d}.{row['module']:<5} "
            f"{row['error_mean']*100:8.3f}% (max {row['error_max']*100:8.3f}%)"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    keep = [f"{row['layer']}.{row['module']}" for row in rows[: args.keep]]
    print("keep_bf16=" + ",".join(keep))
    print(f"wrote {args.out}")

    for handle in handles:
        handle.remove()


if __name__ == "__main__":
    main()
