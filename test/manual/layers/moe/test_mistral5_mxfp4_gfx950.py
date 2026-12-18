"""Compare the gfx950 Mistral 5 experts with a dequantized CPU reference."""

from types import SimpleNamespace

import pytest
import torch


def _is_gfx950():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    )


def _dequant_weight(packed, scale):
    fp4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = fp4[codes % 8] * torch.where(codes < 8, 1, -1)
    return torch.ldexp(values, (scale.int() - 127).repeat_interleave(32, dim=-1))


def _qdq_activation(x):
    groups = x.float().unflatten(-1, (-1, 32))
    amax = groups.abs().amax(dim=-1, keepdim=True)
    mantissa, exponent = torch.frexp(amax / 448)
    exponent = (exponent - (mantissa == 0.5).int()).clamp(-127, 127)
    q = torch.ldexp(groups, -exponent).to(torch.float8_e4m3fn)
    return torch.ldexp(q.float(), exponent).flatten(-2)


@pytest.mark.skipif(not _is_gfx950(), reason="requires ROCm gfx950")
def test_mistral5_mx_passes_model_config_gate_only_on_gfx950(monkeypatch):
    from sglang.srt.configs import model_config

    config = SimpleNamespace(
        quantization=None,
        is_draft_model=False,
        _parse_quant_hf_config=lambda: {"quant_method": "mistral5_mx"},
        _find_quant_modelslim_config=lambda: None,
    )
    model_config.ModelConfig._verify_quantization(config)
    assert config.quantization == "mistral5_mx"
    monkeypatch.setattr(model_config, "is_gfx95_supported", lambda: False)
    with pytest.raises(ValueError, match="mistral5_mx .*not supported in ROCm"):
        model_config.ModelConfig._verify_quantization(config)


@pytest.mark.skipif(not _is_gfx950(), reason="requires ROCm gfx950")
@pytest.mark.parametrize("tokens", [1, 3, 73])
def test_experts_match_dequantized_reference(tokens):
    from sglang.kernels.ops.moe.mistral5_mxfp4_gfx950 import fused_mxfp4_experts

    rng = torch.Generator().manual_seed(7)
    e, h, full_i, topk = (65 if tokens == 73 else 4), 96, 320, 2
    clamp = 16.0
    x = (torch.randn(tokens, h, generator=rng) * 4).bfloat16()
    ids = torch.randint(e, (tokens, topk), dtype=torch.int32, generator=rng)
    weights = torch.rand(tokens, topk, generator=rng)
    if tokens > 1:
        x[0, :32] = 0  # An all-zero MXFP8 block must stay finite.
        ids[0, -1] = -1
        ids[-1] = -1  # Keep weights nonzero to test the sentinel, not just 0*x.
    w1 = torch.randint(256, (e, full_i, h // 2), dtype=torch.uint8, generator=rng)
    w2 = torch.randint(256, (e, h, full_i // 2), dtype=torch.uint8, generator=rng)
    s1 = torch.randint(119, 126, (e, full_i, h // 32), dtype=torch.uint8, generator=rng)
    s2 = torch.randint(119, 125, (e, h, full_i // 32), dtype=torch.uint8, generator=rng)

    expected_weights = weights.masked_fill(ids < 0, 0.0)
    expert = ids.clamp_min(0).long()
    xd = _qdq_activation(x)
    gpu_inputs = x.cuda(), ids.cuda(), weights.cuda()
    for start in (0, full_i // 2):
        end = start + full_i // 2
        packed = (
            w1[:, start:end],
            s1[:, start:end],
            w2[..., start // 2 : end // 2],
            s2[..., start // 32 : end // 32],
        )
        w1_ref = _dequant_weight(packed[0], packed[1])
        w2_ref = _dequant_weight(packed[2], packed[3])
        gate = torch.einsum("mh,mkih->mki", xd, w1_ref[expert]).bfloat16()
        act = (clamp * torch.tanh(gate.float() / clamp)).bfloat16().float()
        act = _qdq_activation(act.clamp_min(0).square().bfloat16())
        down = torch.einsum("mki,mkhi->mkh", act, w2_ref[expert])
        expected = (down * expected_weights[..., None]).sum(dim=1).bfloat16()

        x_gpu, ids_gpu, weights_gpu = gpu_inputs
        actual = fused_mxfp4_experts(
            x_gpu,
            *(p.contiguous().cuda() for p in packed),
            ids_gpu,
            weights_gpu,
            clamp,
        ).cpu()
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)
        if tokens > 1:
            assert actual[-1].count_nonzero() == 0
