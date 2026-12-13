import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.models import hunyuan_v4
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    _decode_indexer_block_scale,
    _load_fused_indexer_wk,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def _ref_ue8m0_dequant(
    weight: torch.Tensor, scale_u8: torch.Tensor, block_size: list[int]
) -> torch.Tensor:
    scale_f32 = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0).masked_fill(
        scale_u8 == 255, float("nan")
    )
    scale_rep = scale_f32.repeat_interleave(block_size[0], dim=-2).repeat_interleave(
        block_size[1], dim=-1
    )[: weight.shape[0], : weight.shape[1]]
    return (weight.to(torch.float32) * scale_rep).to(torch.bfloat16)


def _load_wk_pair(weight, scale, quant_config, scale_suffix="weight_scale_inv"):
    fused_name = "model.layers.0.self_attn.indexer.wk_weights_proj.weight"
    fused = nn.Parameter(
        torch.zeros(weight.shape[0] + 2, weight.shape[1], dtype=torch.bfloat16),
        requires_grad=False,
    )
    pending = {}
    assert _load_fused_indexer_wk(
        f"model.layers.0.self_attn.indexer.wk.{scale_suffix}",
        scale,
        {fused_name: fused},
        pending,
        quant_config,
    )
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight",
        weight,
        {fused_name: fused},
        pending,
        quant_config,
    )
    assert pending == {}
    return fused


def test_fused_indexer_wk_mxfp8_ue8m0_uint8_and_permute():
    torch.manual_seed(0)
    cfg = SimpleNamespace(index_head_dim=16, qk_rope_head_dim=4, index_n_heads=2)
    wk_weight = (torch.randn(16, 64) * 2.0).to(torch.float8_e4m3fn)
    wk_scale_u8 = torch.tensor(
        [[0, 112], [113, 114], [115, 116], [117, 127]] * 4, dtype=torch.uint8
    )
    wk_name = "model.layers.0.self_attn.indexer.wk.weight"
    perm_w = hunyuan_v4.permute_hyv4_indexer_weight(wk_name, wk_weight, cfg)
    perm_s = hunyuan_v4.permute_hyv4_indexer_weight(
        "model.layers.0.self_attn.indexer.wk.weight_scale", wk_scale_u8, cfg
    )
    fused = _load_wk_pair(perm_w, perm_s, SimpleNamespace(weight_block_size=[1, 32]))
    expected = hunyuan_v4.permute_hyv4_indexer_weight(
        wk_name, _ref_ue8m0_dequant(wk_weight, wk_scale_u8, [1, 32]), cfg
    )
    torch.testing.assert_close(fused[:16], expected, atol=0, rtol=0)
    assert torch.equal(fused[16:], torch.zeros(2, 64, dtype=torch.bfloat16))


@pytest.mark.skipif(
    not hasattr(torch, "float8_e8m0fnu"), reason="torch.float8_e8m0fnu unavailable"
)
def test_fused_indexer_wk_float8_e8m0fnu_scale():
    torch.manual_seed(1)
    wk_weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale_u8 = torch.randint(112, 118, (8, 2), dtype=torch.uint8)
    fused = _load_wk_pair(
        wk_weight,
        scale_u8.view(torch.float8_e8m0fnu),
        SimpleNamespace(weight_block_size=[1, 32]),
    )
    torch.testing.assert_close(
        fused[:8], _ref_ue8m0_dequant(wk_weight, scale_u8, [1, 32]), atol=0, rtol=0
    )


def test_fused_indexer_wk_block128_ue8m0_and_float32_invariance(monkeypatch):
    torch.manual_seed(2)
    wk_weight = torch.randn(16, 128).to(torch.float8_e4m3fn)
    qcfg = SimpleNamespace(weight_block_size=[128, 128])
    out_u8 = _load_wk_pair(wk_weight, torch.tensor([[115]], dtype=torch.uint8), qcfg)
    out_f32 = _load_wk_pair(
        wk_weight, torch.tensor([[2.0 ** (115 - 127)]], dtype=torch.float32), qcfg
    )
    torch.testing.assert_close(out_u8[:16], out_f32[:16], atol=0, rtol=0)

    monkeypatch.setattr(deepseek_weight_loader, "_FLOAT8_E8M0FNU", None)
    decoded = _decode_indexer_block_scale(
        torch.tensor([0, 112, 127, 254, 255], dtype=torch.uint8)
    )
    torch.testing.assert_close(
        decoded[:4],
        torch.tensor([2.0**-127, 2.0**-15, 1.0, 2.0**127], dtype=torch.float32),
        atol=0,
        rtol=0,
    )
    assert torch.isnan(decoded[4])


def test_fused_indexer_wk_duplicate_aliases_inference_and_mismatch():
    torch.manual_seed(3)
    wk_weight = torch.randn(8, 64).to(torch.float8_e4m3fn)
    scale_old = torch.full((8, 2), 112, dtype=torch.uint8)
    scale_new = torch.full((8, 2), 116, dtype=torch.uint8)
    fused_name = "model.layers.0.self_attn.indexer.wk_weights_proj.weight"
    fused = nn.Parameter(torch.zeros(10, 64, dtype=torch.bfloat16), requires_grad=False)
    pending = {}
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight_scale",
        scale_old,
        {fused_name: fused},
        pending,
        None,
    )
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
        scale_new,
        {fused_name: fused},
        pending,
        SimpleNamespace(weight_block_size=None),
    )
    assert list(pending["model.layers.0.self_attn.indexer.wk"]) == ["weight_scale_inv"]
    assert _load_fused_indexer_wk(
        "model.layers.0.self_attn.indexer.wk.weight",
        wk_weight,
        {fused_name: fused},
        pending,
        SimpleNamespace(weight_block_size=None),
    )
    assert pending == {}
    torch.testing.assert_close(
        fused[:8], _ref_ue8m0_dequant(wk_weight, scale_new, [1, 32]), atol=0, rtol=0
    )

    with pytest.raises(ValueError, match="scale shape"):
        _load_wk_pair(
            wk_weight, scale_new, SimpleNamespace(weight_block_size=[128, 128])
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
