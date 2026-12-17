"""Greedy BF16 DeepSeek-V2 routing and sharded experts for synchronous AFD."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open

from .experts import pack_projection


class BF16ExpertBank:
    def __init__(self, path, cfg, shape, shard, progress=None):
        self.shape = shape
        self.layers = []
        root = Path(path)
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        n = shape.experts // cfg.ffn
        if not 0 <= shard < cfg.ffn:
            raise ValueError("Invalid expert shard")
        torch.npu.config.allow_internal_format = True
        with ExitStack() as stack:
            handles = {}

            def load(key, rows, cols):
                name = index[key]
                if name not in handles:
                    handles[name] = stack.enter_context(
                        safe_open(root / name, framework="pt", device="cpu")
                    )
                w = handles[name].get_tensor(key)
                if w.dtype != torch.bfloat16 or w.shape != (rows, cols):
                    raise ValueError(f"Expected BF16 {key} with shape {(rows, cols)}")
                return w

            for i in range(shape.layers):
                layer = f"model.layers.{i + shape.dense}.mlp"
                gate = load(f"{layer}.gate.weight", shape.experts, shape.hidden)
                up, down = [], []
                for e in range(n * shard, n * (shard + 1)):
                    prefix = f"{layer}.experts.{e}."
                    w1 = load(prefix + "gate_proj.weight", shape.width, shape.hidden)
                    w3 = load(prefix + "up_proj.weight", shape.width, shape.hidden)
                    up.append((w1, w3))
                    down.append(
                        load(prefix + "down_proj.weight", shape.hidden, shape.width)
                    )
                self.layers.append(
                    (
                        gate.npu(),
                        pack_projection(up, down=False),
                        pack_projection(down, down=True),
                    )
                )
                torch.npu.synchronize()
                if progress is not None:
                    progress((i + 1) * n, shape.layers * n)
        torch.npu.empty_cache()

    def parameters(self):
        for layer in self.layers:
            yield from layer

    def __len__(self):
        return len(self.layers)

    def route(self, x, layer):
        gate = self.layers[layer][0]
        scores = F.linear(x, gate).float().softmax(-1)
        weights, ids = scores.topk(self.shape.topk, dim=-1)
        if self.shape.renormalize:
            weights = weights / weights.sum(-1, keepdim=True)
        return ids.int(), weights

    def __call__(self, x, counts, layer):
        _, up, down = self.layers[layer]

        def grouped(tensor, weights):
            return torch.ops.npu.npu_grouped_matmul(
                x=[tensor],
                weight=[weights],
                group_list=counts,
                group_list_type=1,
                group_type=0,
                split_item=2,
                output_dtype=torch.bfloat16,
            )[0]

        return grouped(torch_npu.npu_swiglu(grouped(x, up), dim=-1), down)
