"""Compare V2 BF16 FFN-side routing and grouped projections to dense matmuls."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.srt.hardware_backend.npu.afd.bf16 import BF16ExpertBank
from sglang.srt.hardware_backend.npu.afd.config import AFDConfig
from sglang.srt.hardware_backend.npu.afd.experts import checkpoint_shape
from sglang.srt.hardware_backend.npu.moe.routing import (
    npu_moe_init_routing,
    npu_moe_token_unpermute,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(617)
    cfg = AFDConfig(1, 1, "127.0.0.1:29480", transport="camp2p", expert_quant="bf16")
    path = args.model_path
    shape = replace(checkpoint_shape(path, cfg), layers=2)
    bank = BF16ExpertBank(path, cfg, shape, 0)
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def weight(key):
        with safe_open(path / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).float()

    x = torch.randn(4, shape.hidden).bfloat16()
    for layer in range(2):
        prefix = f"model.layers.{shape.dense + layer}.mlp"
        ids, probs = bank.route(x.npu(), layer)
        expected = (
            F.linear(x.float(), weight(prefix + ".gate.weight"))
            .bfloat16()
            .float()
            .softmax(-1)
        )
        top, choices = expected.topk(shape.topk)
        if shape.renormalize:
            top = top / top.sum(-1, keepdim=True)
        torch.testing.assert_close(probs.cpu(), top, rtol=0.02, atol=0.0001)
        # Compare sets to allow different ordering for equal scores.
        torch.testing.assert_close(
            ids.long().cpu().sort().values, choices.sort().values
        )
        perm = npu_moe_init_routing(x.npu(), ids, shape.experts)
        values = bank(perm.hidden_states, perm.expert_tokens, layer)
        actual = npu_moe_token_unpermute(values, perm.expanded_row_idx, probs)
        ref = torch.zeros_like(x, dtype=torch.float32)
        for row, (expert_ids, scales) in enumerate(zip(choices, top)):
            for e, scale in zip(expert_ids.tolist(), scales):
                root = f"{prefix}.experts.{e}."
                gate = F.linear(x[row].float(), weight(root + "gate_proj.weight"))
                up = F.linear(x[row].float(), weight(root + "up_proj.weight"))
                ref[row] += scale * F.linear(
                    F.silu(gate) * up, weight(root + "down_proj.weight")
                )
        out = actual.float().cpu()
        error = (out - ref).norm() / ref.norm()
        cosine = F.cosine_similarity(out, ref).min()
        print(f"{layer=} relative_l2={error.item():.7f} min_cos={cosine.item():.7f}")
        assert error < 0.02 and cosine > 0.999
    print("PASS V2 routing and BF16 experts")


if __name__ == "__main__":
    main()
