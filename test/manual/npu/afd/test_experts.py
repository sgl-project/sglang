"""Compare real W8A8 expert projections against single-expert CPU arithmetic."""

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
    args = parser.parse_args()
    root = args.model_path
    torch.npu.set_device(0)
    torch.manual_seed(17)
    cfg = AFDConfig(1, 8, "127.0.0.1:29480")
    shape = replace(checkpoint_shape(root, cfg), layers=2)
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
        wscale = tensor(name + "_scale").flatten().bfloat16().float()
        accum = F.linear(x.float(), weight.float())
        return (accum * wscale * scale[:, None]).bfloat16().float()

    for layer in (0, 1):
        counts = torch.tensor([4, 0, 3, 1] + [0] * 28, dtype=torch.int64)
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
            clipped += ((gate > 10) | (up.abs() > 10)).sum().item()
            y = F.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
            scales = y.abs().amax(-1).clamp_min(1e-28) / 127
            yq = torch.floor(y / scales[:, None] + 0.5).clamp(-128, 127).to(torch.int8)
            reference.append(linear(layer, expert, 2, yq, scales))
        assert clipped > 0
        ref = torch.cat(reference)
        outputs = []
        for layered in (False, True):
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
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        print("PASS projection equivalence", layer)


if __name__ == "__main__":
    main()
