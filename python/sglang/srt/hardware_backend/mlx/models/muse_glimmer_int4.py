# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from .muse_glimmer_mlx import (
    _OFFSET_NORM_SUFFIXES,
    _RC_PREFIX,
    _RC_SUFFIX_RENAMES,
    Model,
    ModelArgs,
)

_TEXT_PREFIXES = (_RC_PREFIX, "lm_head.")


def _text_tensors(model_dir: Path) -> dict[str, mx.array]:
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    shards = defaultdict(set)
    for name, shard in index["weight_map"].items():
        if name.startswith(_TEXT_PREFIXES):
            if (
                not isinstance(shard, str)
                or Path(shard).name != shard
                or not shard.endswith(".safetensors")
            ):
                raise ValueError(f"Invalid text shard filename {shard!r}")
            shards[shard].add(name)

    tensors = {}
    for shard, expected in shards.items():
        part = {
            name: value
            for name, value in mx.load(str(model_dir / shard)).items()
            if name.startswith(_TEXT_PREFIXES)
        }
        if missing := expected - part.keys():
            raise ValueError(f"Missing text tensor {min(missing)} in {shard}")
        if extra := part.keys() - expected:
            raise ValueError(f"Unexpected text tensor {min(extra)} in {shard}")
        tensors.update(part)
    return tensors


def _take(tensors, name, shape, dtype) -> mx.array:
    value = tensors.pop(name, None)
    if value is None:
        raise ValueError(f"Missing text tensor {name}")
    if value.shape != shape or value.dtype != dtype:
        raise ValueError(
            f"{name} has shape {value.shape} and dtype {value.dtype}, "
            f"expected {shape} and {dtype}"
        )
    return value


def _matrix(tensors, name, rows, cols) -> dict[str, mx.array]:
    if cols % 256:
        raise ValueError(f"{name} input width {cols} must be divisible by 256")
    packed = _take(tensors, name + ".weight_packed", (rows, cols // 2), mx.uint8)
    shape = (rows, cols // 256)
    scale = _take(tensors, name + ".weight_scale", shape, mx.float16)
    offset = _take(tensors, name + ".weight_offset", shape, mx.float16)

    # (code + offset) * scale. MLX uses the same low-nibble-first codes,
    # but needs an additive bias and two 128-column groups per source group.
    bias = (offset.astype(mx.float32) * scale.astype(mx.float32)).astype(mx.float16)
    return {
        "weight": packed.view(mx.uint32),
        "scales": mx.repeat(scale, 2, axis=1),
        "biases": mx.repeat(bias, 2, axis=1),
    }


def load_muse_glimmer_int4(model_dir: Path, config: dict) -> Model:
    """Load text-only fractional_q4 weights into MLX affine layers."""
    quant = config["quantization_config"]
    for key, value in (("format", "packed"), ("bits", 4), ("group_size", 256)):
        if quant.get(key) != value:
            raise ValueError(f"Muse Glimmer fractional_q4 requires {key}={value!r}")
    text_config = config.get("text_config")
    if not isinstance(text_config, dict) or not text_config:
        raise ValueError("Muse Glimmer fractional_q4 requires a nested text_config")
    args = ModelArgs.from_dict(config)
    model = Model(args)
    tensors = _text_tensors(model_dir)
    weights = {}
    for name, layer in model.named_modules():
        source = name.replace("model.", _RC_PREFIX, 1)
        if isinstance(layer, nn.RMSNorm):
            key = source + ".weight"
            for rc, raw in _RC_SUFFIX_RENAMES:
                if key.endswith(raw):
                    key = key.removesuffix(raw) + rc
                    break
            norm = _take(tensors, key, layer.weight.shape, mx.bfloat16).astype(
                mx.float16
            )
            dest = name + ".weight"
            weights[dest] = norm + 1.0 if dest.endswith(_OFFSET_NORM_SUFFIXES) else norm
        elif isinstance(layer, (nn.Linear, nn.Embedding)):
            rows, cols = layer.weight.shape
            if name.endswith("self_attn.q_proj"):
                # Preserve NeoX row order within each head for all three arrays.
                h, d = args.num_attention_heads, args.head_dim
                matrix = _matrix(tensors, source, h * d, cols)
                gate = _matrix(
                    tensors, source.replace("q_proj", "gate_proj"), h * d, cols
                )
                for field, q in matrix.items():
                    matrix[field] = mx.concatenate(
                        [q.reshape(h, d, -1), gate[field].reshape(h, d, -1)], axis=1
                    ).reshape(rows, -1)
            else:
                matrix = _matrix(tensors, source, rows, cols)
            weights.update({f"{name}.{field}": w for field, w in matrix.items()})

    if tensors:
        raise ValueError(f"Unexpected text tensor {min(tensors)}")
    # Only the lazy placeholders pass through quantize. Replace them before eval.
    nn.quantize(model, group_size=128, bits=4)
    model.load_weights(list(weights.items()), strict=True)
    return model.eval()
