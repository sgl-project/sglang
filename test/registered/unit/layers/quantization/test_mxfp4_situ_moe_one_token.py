"""MXFP4 SiTU MoE, native and Quark: one token through AITER against a dequantized
reference, for each AITER activation route whose w13 layout differs.

gfx950 runs every route on both paths. gfx942 runs native A16W4 only: Quark refuses
SiTU there, and its A8W4 requires a relayout that SGLang doesn't apply."""

import functools
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import mxfp4
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.runtime_context import get_context, get_flags
from sglang.srt.utils import is_gfx95_supported, is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (is_gfx95_supported() or is_gfx942_supported()),
    reason="MXFP4 SiTU MoE runs through AITER on gfx950 and gfx942",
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


def _native_layer(monkeypatch, config, weights):
    monkeypatch.setattr(mxfp4, "_use_aiter", True)
    # Kimi-K3's 128 alignment keeps INTER unpadded.
    monkeypatch.setattr(mxfp4, "_aiter_k3_opt", True)
    method = mxfp4.Mxfp4MoEMethod(prefix="model.layers.0.mlp.experts")
    layer = torch.nn.Module()
    layer.hidden_size = HIDDEN
    layer.intermediate_size_per_partition = INTER
    layer.num_local_experts = NUM_EXPERTS
    layer.moe_runner_config = config
    method.create_weights(
        layer,
        num_experts=NUM_EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size_per_partition=INTER,
        params_dtype=torch.bfloat16,
    )
    for name, tensor in weights.items():
        param = getattr(layer, name)
        assert param.shape == tensor.shape, (name, param.shape)
        param.data = tensor.clone()
    method.create_moe_runner(layer, config)
    method.process_weights_after_loading(layer)
    return layer, method.apply


def _quark_layer(monkeypatch, config, weights):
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
    return layer, scheme.apply_weights


def _spy_fused_moe(monkeypatch):
    import aiter.fused_moe

    captured = {}
    fused_moe = aiter.fused_moe.fused_moe

    @functools.wraps(fused_moe)
    def spy(*args, **kwargs):
        captured.update(kwargs)
        return fused_moe(*args, **kwargs)

    monkeypatch.setattr(aiter.fused_moe, "fused_moe", spy)
    return captured


@pytest.mark.parametrize("path", ["native", "quark"])
@pytest.mark.parametrize(
    ("a8w4", "a4w4", "interleaved"),
    [(None, None, False), ("1", None, True), ("1", "1", True)],
    ids=["a16w4", "a8w4", "a8w4_over_a4w4"],
)
def test_one_token_matches_dequantized_reference(
    monkeypatch, weights, path, a8w4, a4w4, interleaved
):
    from aiter.ops.flydsl.moe_common import GateMode

    if not is_gfx95_supported() and (path, a8w4, a4w4) != ("native", None, None):
        pytest.skip("gfx942 serves SiTU MoE as native A16W4 only")

    for name, value in (("AITER_SITUV2_A8W4", a8w4), ("AITER_SITUV2_A4W4", a4w4)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    # Kimi-K3's: w13 loads as [gate; up] and the SiTU betas come from the config.
    config = MoeRunnerConfig(
        activation="situ",
        gate_up_interleaved=False,
        gemm1_alpha=SITU_BETA,
        gemm1_clamp_limit=SITU_LINEAR_BETA,
    )
    captured = _spy_fused_moe(monkeypatch)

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

    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(
            runner_backend=MoeRunnerBackend.AITER, a2a_backend=MoeA2ABackend.NONE
        ),
    ):
        build = _native_layer if path == "native" else _quark_layer
        layer, apply = build(monkeypatch, config, weights)
        layer.dispatcher = SimpleNamespace(expert_mask_gpu=None)
        out = apply(layer, dispatch_output).hidden_states

    gate_mode = GateMode.INTERLEAVE if interleaved else GateMode.SEPARATED
    assert captured.get("gate_mode") == gate_mode.value
    assert captured["w1_scale"].dim() == 2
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
