"""Rank-local ModelSlim W8A8 weights and the two projections of the F service."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from safetensors import safe_open

from .config import Shape


def checkpoint_shape(path, cfg):
    model = SimpleNamespace(**json.loads((Path(path) / "config.json").read_text()))
    shape = Shape.from_model(model, cfg)
    if shape.limit <= 0:
        raise ValueError("Expected a positive DeepSeek-V4 swiglu_limit")
    return shape


class Projection:
    def __init__(self):
        self.weights, self.scales, self.bias = [], [], []

    def append(self, weights, scales):
        # The GMM ABI is expert-major [E, K, N], packed to FRACTAL_NZ.
        w = torch.stack(weights).transpose(1, 2).contiguous().npu()
        self.weights.append(torch_npu.npu_format_cast(w, 29))
        self.scales.append(torch.stack(scales).bfloat16().npu())
        if not self.bias:
            self.zero = torch.zeros_like(self.scales[0], dtype=torch.int32)
        self.bias.append(self.zero)

    def __call__(self, x, scale, counts, layer):
        if isinstance(layer, int):
            return torch.ops.npu.npu_grouped_matmul(
                x=[x],
                weight=[self.weights[layer]],
                scale=[self.scales[layer]],
                per_token_scale=[scale],
                group_list=counts,
                group_list_type=1,
                group_type=0,
                split_item=2,
                output_dtype=torch.bfloat16,
            )[0]
        return torch.ops.afd_ascend.grouped_matmul_layered(
            [x],
            self.weights,
            self.bias,
            self.scales,
            layer,
            counts,
            per_token_scale=scale,
            group_list_type=1,
            split_item=3,
            output_dtype=torch.bfloat16,
        )[0]


class ExpertBank:
    def __init__(self, path, cfg, shape, shard):
        from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant

        self.activate = _clipped_swiglu_quant
        self.shape = shape
        self.layered = cfg.executor == "layered"
        self.up = Projection()
        self.down = Projection()
        path = Path(path)
        index = json.loads(
            (path / "quant_model_weights.safetensors.index.json").read_text()
        )["weight_map"]
        quant = json.loads((path / "quant_model_description.json").read_text())
        n = shape.experts // cfg.ffn
        if not 0 <= shard < cfg.ffn:
            raise ValueError("FFN shard out of range")
        torch.npu.config.allow_internal_format = True
        with ExitStack() as stack:
            files = {}

            def tensor(key):
                file = index[key]
                if file not in files:
                    files[file] = stack.enter_context(
                        safe_open(path / file, framework="pt", device="cpu")
                    )
                return files[file].get_tensor(key)

            def linear(key, rows, cols):
                w = tensor(key)
                sc = tensor(key + "_scale").flatten()
                if (
                    quant[key] != "W8A8_DYNAMIC"
                    or w.dtype != torch.int8
                    or w.shape != (rows, cols)
                    or sc.numel() != rows
                ):
                    raise ValueError(f"Expected per-channel W8A8_DYNAMIC: {key}")
                if torch.count_nonzero(tensor(key + "_offset")).item():
                    raise ValueError(f"Asymmetric expert weights unsupported: {key}")
                return w, sc

            for layer in range(shape.layers + cfg.draft_layers):
                prefix = shape.layer_key(layer)
                w13, s13, w2, s2 = [], [], [], []
                for expert in range(n * shard, n * (shard + 1)):
                    root = f"{prefix}.ffn.experts.{expert}"
                    gate, gs = linear(root + ".w1.weight", shape.width, shape.hidden)
                    up, us = linear(root + ".w3.weight", shape.width, shape.hidden)
                    down, ds = linear(root + ".w2.weight", shape.hidden, shape.width)
                    w13.append(torch.cat((gate, up)))
                    s13.append(torch.cat((gs, us)))
                    w2.append(down)
                    s2.append(ds)
                self.up.append(w13, s13)
                self.down.append(w2, s2)
                torch.npu.synchronize()
                if not layer % 8:
                    print(f"shard={shard} loaded {prefix}", flush=True)
        torch.npu.empty_cache()

    def __call__(self, x, scale, counts, info):
        layer = info[2:3].clone() if self.layered else int(info[2].item())
        if isinstance(layer, int) and not 0 <= layer < len(self.up.weights):
            raise ValueError("Invalid remote layer index")
        h = self.up(x, scale, counts, layer)
        # The fused W8A8 layered operator drops the V4 clamp. Keep SGLang's
        # clip-before-SiLU and dynamic rounding for both executor variants.
        act, next_scale = self.activate(h, self.shape.limit, counts)
        return self.down(act, next_scale, counts, layer)
