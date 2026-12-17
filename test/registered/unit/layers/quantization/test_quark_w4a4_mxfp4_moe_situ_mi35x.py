"""Quark MXFP4 SiTU MoE on gfx950: one token through AITER against a dequantized
reference, for each AITER activation route whose w13 layout differs."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_gfx95_supported(), reason="AITER's A8W4 SiTU route is gfx950's"
)

# The shape of AITER's tuned Kimi-K3 SiTU configs (kimik3_a8w4_tuned_fmoe.csv).
HIDDEN, INTER, NUM_EXPERTS, TOP_K = 3584, 384, 896, 16
SITU_BETA, SITU_LINEAR_BETA = 4.0, 25.0
# e2m1 code -> value; the low nibble of each byte is the even element.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_VALUES += tuple(-v for v in _FP4_VALUES)


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(0)

    def u8(shape, low, high):
        return torch.empty(shape, dtype=torch.uint8, device="cuda").random_(
            low, high, generator=g
        )

    def mxfp4(rows, k):
        # e8m0 scales 2^-9 .. 2^-4 keep the SiTU inputs out of tanh saturation.
        return (
            u8((NUM_EXPERTS, rows, k // 2), 0, 256),
            u8((NUM_EXPERTS, rows, k // 32), 118, 124),
        )

    w13, w13_scale = mxfp4(2 * INTER, HIDDEN)
    w2, w2_scale = mxfp4(HIDDEN, INTER)
    return {
        "w13_weight": w13,
        "w13_weight_scale": w13_scale,
        "w2_weight": w2,
        "w2_weight_scale": w2_scale,
    }


def _dequant(packed, scale):
    lut = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=packed.device)
    values = torch.stack(
        (lut[(packed & 0xF).long()], lut[(packed >> 4).long()]), dim=-1
    ).flatten(-2)
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, dim=-1)


def _situ(gate, up):
    gate = SITU_BETA * torch.tanh(gate / SITU_BETA) * torch.sigmoid(gate)
    return gate * SITU_LINEAR_BETA * torch.tanh(up / SITU_LINEAR_BETA)


def _interleave_gate_up(w13):
    return w13.view(2, INTER // 16, 16, -1).transpose(0, 1).reshape(w13.shape)


def _reference(weights, x, topk_weights, topk_ids, read_w13=lambda w13: w13):
    """fp32 MoE on the checkpoint weights; w13 rows are [gate; up]."""
    out = torch.zeros(HIDDEN, dtype=torch.float32, device=x.device)
    for weight, expert in zip(topk_weights[0].tolist(), topk_ids[0].tolist()):
        w13 = _dequant(
            weights["w13_weight"][expert], weights["w13_weight_scale"][expert]
        )
        gate_up = read_w13(w13) @ x[0].float()
        w2 = _dequant(weights["w2_weight"][expert], weights["w2_weight_scale"][expert])
        out += weight * (w2 @ _situ(gate_up[:INTER], gate_up[INTER:]))
    return out


def _cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0).item()


@pytest.mark.parametrize(
    ("a8w4", "a4w4", "interleaved"),
    [(None, None, False), ("1", None, True), ("1", "1", True)],
    ids=["a16w4", "a8w4", "a8w4_over_a4w4"],
)
def test_one_token_matches_dequantized_reference(
    monkeypatch, weights, a8w4, a4w4, interleaved
):
    from aiter.ops.flydsl.moe_common import GateMode

    for name, value in (("AITER_SITUV2_A8W4", a8w4), ("AITER_SITUV2_A4W4", a4w4)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    config = MoeRunnerConfig(
        activation="situ",
        gemm1_alpha=SITU_BETA,
        gemm1_clamp_limit=SITU_LINEAR_BETA,
    )
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in weights.items():
        layer.register_parameter(
            name, torch.nn.Parameter(tensor.clone(), requires_grad=False)
        )
    layer.moe_runner_config = config
    scheme.create_moe_runner(layer, config)
    scheme.process_weights_after_loading(layer)
    layer.dispatcher = SimpleNamespace(expert_mask_gpu=None)

    captured = {}
    run = scheme.runner.run

    def spy(dispatch_output, quant_info):
        captured["quant_info"] = quant_info
        return run(dispatch_output, quant_info)

    monkeypatch.setattr(scheme.runner, "run", spy)

    g = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(1, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g)
    topk_ids = torch.randperm(NUM_EXPERTS, device="cuda", generator=g)[:TOP_K]
    topk_weights = torch.randn(TOP_K, device="cuda", generator=g).softmax(-1)
    topk_ids = topk_ids.view(1, TOP_K).to(torch.int32)
    topk_weights = topk_weights.view(1, TOP_K)
    dispatch_output = StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None
        ),
    )

    out = scheme.apply_weights(layer, dispatch_output).hidden_states

    gate_mode = GateMode.INTERLEAVE if interleaved else GateMode.SEPARATED
    assert captured["quant_info"].fused_moe_kwargs == {"gate_mode": gate_mode.value}
    assert captured["quant_info"].w13_scale.dim() == 2
    expected = _reference(weights, x, topk_weights, topk_ids)
    misread = _reference(
        weights, x, topk_weights, topk_ids, read_w13=_interleave_gate_up
    )
    # Reading gate and up from the wrong rows gives an unrelated output.
    misread_cosine = _cosine(misread, expected)
    assert misread_cosine < 0.5, f"misread vs reference cosine {misread_cosine}"
    cosine = _cosine(out[0], expected)
    assert cosine > 0.99, f"AITER vs reference cosine {cosine}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
