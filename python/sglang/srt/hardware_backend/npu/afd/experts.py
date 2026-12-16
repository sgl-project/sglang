"""Rank-local ModelSlim weights and the two projections of the F service."""

import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
from safetensors import safe_open

from .config import Shape


def checkpoint_shape(path, cfg):
    data = json.loads((Path(path) / "config.json").read_text())
    if data.get("model_type") == "deepseek_v41":
        from sglang.srt.configs.deepseek_v41 import normalize_deepseek_v41_config

        data = normalize_deepseek_v41_config(data)
    model = SimpleNamespace(**data)
    shape = Shape.from_model(model, cfg)
    if cfg.expert_quant != "bf16" and shape.limit <= 0:
        raise ValueError("Expected a positive DeepSeek-V4 swiglu_limit")
    return shape


def pack_projection(weights, *, down):
    # Each gate/up pair is contiguous in the final [E, 2D, H] stack.
    # Stack both views directly to avoid an extra host copy per expert.
    if down:
        w = torch.stack(weights)
    else:
        flat = [w for pair in weights for w in pair]
        w = torch.stack(flat).view(len(weights), -1, flat[0].shape[-1])
    # Materialize the GMM layout [E, K, N] on the device.
    return torch_npu.npu_format_cast(w.npu().transpose(1, 2).contiguous(), 29)


class Projection:
    def __init__(self):
        self.weights, self.scales, self.bias = [], [], []

    def append(self, weights, scales, compensation=None, *, down=False, fused_up=False):
        w = pack_projection(weights, down=down)
        if compensation is not None:
            # ModelSlim packs two adjacent outputs into each byte. The A3
            # layered ABI expects eight outputs per int32 and the FP32 scale
            # bit pattern zero extended into the low word of an int64.
            self.weights.append(w.view(torch.int32).contiguous())
            encoded = torch.stack(scales).view(torch.int32).long() & 0xFFFFFFFF
            self.scales.append((encoded[:, None, :] if down else encoded).npu())
            self.bias.append(torch.stack(compensation).npu())
            return
        self.weights.append(w)
        scale = torch.stack(scales).bfloat16()
        if fused_up:
            # Native W8A8 takes BF16 model scales widened to FP32 and no W13 bias.
            self.scales.append(scale.float().npu())
            return
        self.scales.append(scale.npu())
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
    def __init__(self, path, cfg, shape, shard, progress=None):
        from sglang.srt.hardware_backend.npu.moe.activation import _clipped_swiglu_quant

        if cfg.fused_activation:
            from .activation import clipped_swiglu_quant

            self.activate = clipped_swiglu_quant
        else:
            self.activate = _clipped_swiglu_quant
        self.shape = shape
        self.layered = cfg.executor == "layered"
        self.elastic = bool(cfg.elastic_dir)
        self.int4 = cfg.expert_quant == "w4a8"
        self.unclipped = cfg.w8a8_unclipped
        self.up = Projection()
        self.down = Projection()
        self.gates = []
        path = Path(path)
        index = json.loads(
            (path / "quant_model_weights.safetensors.index.json").read_text()
        )["weight_map"]
        quant = json.loads((path / "quant_model_description.json").read_text())
        if self.int4 and (
            quant.get("group_size", 0) != 0 or shape.hidden % 8 or shape.width % 8
        ):
            raise ValueError("Expected per-channel packed W4A8 with aligned dimensions")
        scheme = cfg.expert_quant.upper() + "_DYNAMIC"
        owned = cfg.expert_range(shape.experts, shard)
        n = (
            len(owned)
            if cfg.transport == "camp2p"
            else cfg.experts_per_rank(shape.experts)
        )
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
                    quant[key] != scheme
                    or w.dtype != torch.int8
                    or w.shape != (rows // (2 if self.int4 else 1), cols)
                    or sc.numel() != rows
                ):
                    raise ValueError(f"Expected per-channel {scheme}: {key}")
                if torch.count_nonzero(tensor(key + "_offset")).item():
                    raise ValueError(f"Asymmetric expert weights unsupported: {key}")
                if self.int4:
                    bias = tensor(key.removesuffix("weight") + "scale_bias")
                    if (
                        sc.dtype != torch.float32
                        or bias.dtype != torch.float32
                        or bias.ndim != 2
                        or bias.shape[0] != rows
                    ):
                        raise ValueError(
                            f"Expected FP32 per-channel scales and compensation: {key}"
                        )
                    # EP owns the complete K axis, including all W2 segments.
                    return w, sc, bias.sum(dim=1)
                return w, sc, None

            layers = shape.layers + cfg.draft_layers
            for layer in range(layers):
                prefix = shape.layer_key(layer)
                if shape.route_on_ffn:
                    gate = tensor(f"{prefix}.ffn.gate.weight")
                    is_hash = layer < shape.hash_layers
                    bias = tensor(
                        f"{prefix}.ffn.gate.{'tid2eid' if is_hash else 'bias'}"
                    )
                    if gate.dtype != torch.bfloat16 or gate.shape != (
                        shape.experts,
                        shape.hidden,
                    ):
                        raise ValueError(f"Invalid BF16 gate at {prefix}")
                    if is_hash:
                        if (
                            bias.ndim != 2
                            or bias.shape[1] != shape.topk
                            or bias.dtype != torch.int32
                            or bias.min() < 0
                            or bias.max() >= shape.experts
                        ):
                            raise ValueError(f"Invalid hash router at {prefix}")
                    else:
                        if bias.shape != (shape.experts,) or bias.dtype not in (
                            torch.float32,
                            torch.bfloat16,
                        ):
                            raise ValueError(f"Invalid router bias at {prefix}")
                        bias = bias.float()
                    self.gates.append((gate.npu(), bias.npu()))
                w13, s13, w2, s2 = [], [], [], []
                b13, b2 = [], []
                for expert in owned:
                    root = f"{prefix}.ffn.experts.{expert}"
                    gate, gs, gb = linear(
                        root + ".w1.weight", shape.width, shape.hidden
                    )
                    up, us, ub = linear(root + ".w3.weight", shape.width, shape.hidden)
                    down, ds, db = linear(
                        root + ".w2.weight", shape.hidden, shape.width
                    )
                    w13.append((gate, up))
                    s13.append(torch.cat((gs, us)))
                    w2.append(down)
                    s2.append(ds)
                    if self.int4:
                        b13.append(torch.cat((gb, ub)))
                        b2.append(db)
                # CAM still returns one count per local slot. The unused
                # tail has zero counts and never receives a routed token.
                for tensors in (w13, s13, w2, s2, b13, b2):
                    if tensors and len(tensors) < n:
                        tensors.extend([tensors[-1]] * (n - len(tensors)))
                self.up.append(w13, s13, b13 or None, fused_up=self.unclipped)
                self.down.append(w2, s2, b2 or None, down=True)
                torch.npu.synchronize()
                if progress is not None:
                    progress((layer + 1) * len(owned), layers * len(owned))
                if not layer % 8:
                    print(f"shard={shard} loaded {prefix}", flush=True)
        torch.npu.empty_cache()

    def parameters(self):
        for gate in self.gates:
            yield from gate
        for proj in (self.up, self.down):
            yield from proj.weights
            yield from proj.scales
            if self.int4:
                yield from proj.bias

    def __len__(self):
        return len(self.up.weights)

    def route(self, x, layer, input_ids=None):
        from sgl_kernel_npu.operators.moe import moe_gating_top_k

        # Same text gate as fused_topk_npu. Only the expert projections
        # take INT8 inputs. A applies the routed scaling factor after E2A.
        gate, bias = self.gates[layer]
        logits = torch.nn.functional.linear(x, gate)
        if layer < self.shape.hash_layers:
            if input_ids is None or input_ids.numel() != len(x):
                raise ValueError("Missing hash token IDs")
            # Match HashTopK's BF16 normalization, then widen for unpermute.
            ids = bias.index_select(0, input_ids.reshape(-1).int())
            scores = torch.nn.functional.softplus(logits).sqrt()
            values = scores.gather(1, ids.long())
            return ids, (values / (values.sum(-1, keepdim=True) + 1e-20)).float()
        weights, ids, _ = moe_gating_top_k(
            x=logits.float(),
            k=self.shape.topk,
            bias=bias,
            norm_type=2,
            routed_scaling_factor=1.0,
        )
        return ids.int(), weights.float()

    def __call__(self, x, scale, counts, info):
        layer = info[2:3].clone() if self.layered else int(info[2].item())
        if self.elastic:
            # The drain must complete the same graph and E2A as real
            # work. Map its layer to zero for GMM only, leaving info
            # intact for serve_cam to check after stream completion.
            if self.layered:
                layer.masked_fill_(layer == len(self), 0)
            elif layer == len(self):
                layer = 0
        if isinstance(layer, int) and not 0 <= layer < len(self.up.weights):
            raise ValueError("Invalid remote layer index")
        if self.int4 or self.unclipped:
            act, next_scale = torch.ops.afd_ascend.gmm_swiglu_quant_v2_layered(
                x,
                self.up.weights,
                self.up.scales,
                self.up.bias,
                scale,
                counts,
                layer,
                dequant_mode=0,
                quant_mode=0,
                group_list_type=1,
                swiglu_limit=0.0 if self.unclipped else self.shape.limit,
            )
            return self.down(act, next_scale, counts, layer)
        h = self.up(x, scale, counts, layer)
        # The fused W8A8 layered operator drops the V4 clamp. Keep SGLang's
        # clip-before-SiLU and dynamic rounding for both executor variants.
        act, next_scale = self.activate(h, self.shape.limit, counts)
        return self.down(act, next_scale, counts, layer)
