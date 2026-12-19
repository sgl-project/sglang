"""Block E4M3 Marlin experts, independent of the LoRA provider."""

from types import SimpleNamespace

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-large")


@pytest.mark.parametrize("tokens", [1, 73])
def test_block_fp8_marlin_moe(tokens):
    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("Marlin requires SM80+")
    rng = torch.Generator(device="cuda").manual_seed(42)
    experts, hidden, inter, block = 8, 512, 256, 128
    layer = SimpleNamespace()

    def projection(name, n, k):
        weight = torch.randn(experts, n, k, generator=rng, device="cuda").to(
            torch.float8_e4m3fn
        )
        scales = (
            torch.randint(
                -7, -3, (experts, n // block, k // block), generator=rng, device="cuda"
            )
            .float()
            .exp2()
        )
        setattr(
            layer, name + "_weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        setattr(
            layer,
            name + "_weight_scale_inv",
            torch.nn.Parameter(scales, requires_grad=False),
        )
        return weight.float() * scales.repeat_interleave(block, 1).repeat_interleave(
            block, 2
        )

    w13 = projection("w13", 2 * inter, hidden)
    w2 = projection("w2", hidden, inter)
    prepare_moe_fp8_layer_for_marlin(layer, [block, block], torch.bfloat16)
    x = torch.randn(tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=rng)
    logits = torch.randn(tokens, experts, device="cuda", generator=rng)
    weights, ids = logits.softmax(-1).topk(2)
    actual = fused_marlin_moe(
        hidden_states=x,
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        w1_scale=layer.w13_weight_scale,
        w2_scale=layer.w2_weight_scale,
        gating_output=logits,
        topk_weights=weights,
        topk_ids=ids.int(),
        num_bits=8,
        quant_type_id=scalar_types.float8_e4m3fn.id,
    )
    gate, up = (
        torch.einsum("mk,mrnk->mrn", x.float(), w13[ids])
        .bfloat16()
        .float()
        .chunk(2, -1)
    )
    act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
    expected = (torch.einsum("mrn,mrkn->mrk", act, w2[ids]) * weights[..., None]).sum(1)
    error = (actual.float() - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert actual.shape == x.shape
    assert error.max() < 0.02
