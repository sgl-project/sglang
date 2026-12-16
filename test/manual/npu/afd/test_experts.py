"""Compare real W8A8 and packed W4A8 experts with independent CPU arithmetic."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.srt.hardware_backend.npu.afd.cam import load_ops
from sglang.srt.hardware_backend.npu.afd.config import AFDConfig
from sglang.srt.hardware_backend.npu.afd.experts import ExpertBank, checkpoint_shape


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--expert-quant", choices=("w4a8", "w8a8"), default="w8a8")
    parser.add_argument("--experts-per-shard", type=int, default=32)
    parser.add_argument("--fused-activation", action="store_true")
    parser.add_argument("--w8a8-unclipped", action="store_true")
    parser.add_argument(
        "--check-ffn-router", action="store_true", help="V4 or V4.1 CAMP2P"
    )
    args = parser.parse_args()
    root = args.model_path
    torch.npu.set_device(0)
    torch.manual_seed(17)
    cfg = AFDConfig(
        1,
        8,
        "127.0.0.1:29480",
        executor="layered",
        transport="camp2p" if args.check_ffn_router else "async",
        v4_route_on_ffn=args.check_ffn_router
        and json.loads((root / "config.json").read_text())["model_type"]
        == "deepseek_v4",
        expert_quant=args.expert_quant,
        fused_activation=args.fused_activation,
        w8a8_unclipped=args.w8a8_unclipped,
    )
    n = args.experts_per_shard
    assert n >= 4
    shape = checkpoint_shape(root, cfg)
    if args.check_ffn_router and not shape.route_on_ffn:
        parser.error("--check-ffn-router needs a V4 or V4.1 text checkpoint")
    if shape.experts % n:
        parser.error("--experts-per-shard must divide the expert count")
    cfg = replace(cfg, ffn=shape.experts // n)
    last = max(1, shape.hash_layers)
    shape = replace(shape, layers=last + 1)
    load_ops()
    bank = ExpertBank(root, cfg, shape, 0)
    index = json.loads(
        (root / "quant_model_weights.safetensors.index.json").read_text()
    )["weight_map"]

    def tensor(name):
        with safe_open(root / index[name], framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def linear(layer, expert, proj, x, scale):
        name = f"layers.{layer}.ffn.experts.{expert}.w{proj}.weight"
        weight = tensor(name)
        wscale = tensor(name + "_scale").flatten()
        if bank.int4:
            weight = torch.stack(((weight << 4) >> 4, weight >> 4), dim=1).flatten(0, 1)
            # Hardware compensates a shift of -8 in the activation. The
            # independent reference multiplies the signed values directly.
            bias = tensor(name.removesuffix("weight") + "scale_bias").sum(-1)
            torch.testing.assert_close(bias, 8 * wscale * weight.int().sum(-1))
        else:
            wscale = wscale.bfloat16().float()
        accum = F.linear(x.float(), weight.float())
        value = accum * wscale * scale[:, None]
        if args.w8a8_unclipped and proj != 2:
            return value
        return value.bfloat16().float()

    if shape.hash_layers:
        # A replay must re-read live token IDs even when activations and
        # bucket size stay fixed. Compare with the attention-side BF16 math.
        table = tensor("layers.0.ffn.gate.tid2eid")
        gate = tensor("layers.0.ffn.gate.weight").npu()
        x = torch.randn(64, shape.hidden, dtype=torch.bfloat16).npu()
        tokens = torch.arange(len(x), dtype=torch.int32).npu()
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        with torch.npu.stream(stream):
            scores = F.softplus(F.linear(x, gate)).sqrt()
            bank.route(x, 0, tokens)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                ids, weights = bank.route(x, 0, tokens)
            for offset in (0, table.size(0) - len(x), 1):
                live = torch.arange(len(x)) + offset
                tokens.copy_(live.int())
                graph.replay()
                expected = table[live]
                torch.testing.assert_close(ids.cpu(), expected)
                chosen = scores.gather(1, expected.long().npu())
                reference = chosen / (chosen.sum(-1, keepdim=True) + 1e-20)
                torch.testing.assert_close(
                    weights.cpu(), reference.float().cpu(), rtol=0, atol=0
                )
        print("PASS hash router replay", tuple(ids.shape))
    for layer in (0, last):
        if args.check_ffn_router and layer >= shape.hash_layers:
            x = torch.randn(64, shape.hidden, dtype=torch.bfloat16).npu()
            ids, weights = bank.route(x, layer)
            ids = ids.long().cpu()
            # Compare after the BF16 router projection. Bias affects the
            # selected set, but must not contribute to the mixture weights.
            gate = tensor(f"layers.{layer}.ffn.gate.weight").npu()
            logits = F.linear(x, gate).float().cpu()
            bias = tensor(f"layers.{layer}.ffn.gate.bias").float()
            scores = F.softplus(logits).sqrt()
            chosen = scores.gather(1, ids)
            ranked = scores + bias
            selected = ranked.gather(1, ids).sort(descending=True).values
            torch.testing.assert_close(
                selected, ranked.topk(shape.topk).values, atol=1e-5, rtol=1e-5
            )
            assert (ids.sort().values.diff(dim=1) > 0).all()
            expected = chosen / chosen.sum(-1, keepdim=True)
            torch.testing.assert_close(weights.cpu(), expected, atol=1e-5, rtol=1e-5)
            print("PASS text router", layer, tuple(ids.shape))
        counts = torch.tensor([4, 0, 3, 1] + [0] * (n - 4), dtype=torch.int64)
        x = torch.randint(-127, 128, (128, shape.hidden), dtype=torch.int8)
        scale = torch.tensor([0.015, 0.05, 0.1, 0.45] * 32)
        info = torch.tensor([8, 0, layer], dtype=torch.int64)
        reference = []
        start = 0
        clipped = 0
        for expert, count in enumerate(counts.tolist()):
            if not count:
                continue
            rows = slice(start, start + count)
            start += count
            gate, up = [linear(layer, expert, p, x[rows], scale[rows]) for p in (1, 3)]
            limit = shape.limit
            clipped += ((gate > limit) | (up.abs() > limit)).sum().item()
            if not args.w8a8_unclipped:
                gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
            y = F.silu(gate) * up
            scales = y.abs().amax(-1).clamp_min(1e-28) / 127
            yq = torch.floor(y / scales[:, None] + 0.5).clamp(-128, 127).to(torch.int8)
            reference.append(linear(layer, expert, 2, yq, scales))
        assert clipped > 0
        ref = torch.cat(reference)
        outputs = []
        for layered in (True,) if bank.int4 or args.w8a8_unclipped else (False, True):
            bank.layered = layered
            out = (
                bank(x.npu(), scale.npu(), counts.npu(), info.npu())[:start]
                .float()
                .cpu()
            )
            cosine = F.cosine_similarity(out, ref).min().item()
            error = (out - ref).norm().item() / ref.norm().item()
            print(
                f"layer={layer} layered={layered} clipped={clipped} min_cos={cosine:.8f} relative_l2={error:.7f}"
            )
            assert cosine > 0.999 and error < 0.02
            outputs.append(out)
        if len(outputs) == 2:
            torch.testing.assert_close(*outputs, atol=0, rtol=0)
        print("PASS projection equivalence", layer)


if __name__ == "__main__":
    main()
