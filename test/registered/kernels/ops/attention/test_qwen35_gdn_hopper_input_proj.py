"""Hopper 27B projection preparation and its small-batch fallback."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models import qwen3_5
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="Hopper 27B input projections",
)


class _Linear(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16) * 0.02,
            requires_grad=False,
        )
        self.bias = None
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


def _model():
    config = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    gdn = qwen3_5.Qwen3_5GatedDeltaNet.__new__(qwen3_5.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn.config = config
    gdn.in_proj_qkvz, gdn.in_proj_ba = _Linear(16384), _Linear(96)
    gdn._fused_in_proj_weight = None
    gdn._fused_in_proj_qkvz_width = 0
    gdn._fused_in_proj_min_tokens = 0
    gdn.alt_stream = None
    gdn._fused_input_proj_cpu_enabled = SimpleNamespace(value=False)
    backbone = qwen3_5.Qwen3_5ForCausalLM.__new__(qwen3_5.Qwen3_5ForCausalLM)
    torch.nn.Module.__init__(backbone)
    backbone.config = config
    backbone.gdn = gdn
    wrapper = qwen3_5.Qwen3_5ForConditionalGeneration.__new__(
        qwen3_5.Qwen3_5ForConditionalGeneration
    )
    torch.nn.Module.__init__(wrapper)
    wrapper.model = backbone
    return wrapper, gdn


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("SGLANG_QWEN35_PACKED_IN_PROJ", "1")
    monkeypatch.setattr(
        qwen3_5, "get_lora", lambda: SimpleNamespace(enable_lora=False, lora_paths=None)
    )
    monkeypatch.setattr(qwen3_5, "get_parallel", lambda: SimpleNamespace(tp_size=1))
    monkeypatch.setattr(qwen3_5, "check_cuda_graph_backend", lambda *args: False)
    monkeypatch.setattr(qwen3_5, "get_is_capture_mode", lambda: False)
    torch.manual_seed(42)
    return _model()


def test_cuda_default_keeps_the_original_projection_path(model, monkeypatch):
    wrapper, gdn = model
    monkeypatch.delenv("SGLANG_QWEN35_PACKED_IN_PROJ", raising=False)
    pointers = (gdn.in_proj_qkvz.weight.data_ptr(), gdn.in_proj_ba.weight.data_ptr())
    wrapper.prepare_before_cuda_graph_capture(None)
    assert gdn._fused_in_proj_weight is None
    assert gdn._fused_in_proj_min_tokens == 0
    assert pointers == (
        gdn.in_proj_qkvz.weight.data_ptr(),
        gdn.in_proj_ba.weight.data_ptr(),
    )


def test_dense_wrapper_prepares_aliased_weights_before_capture(model):
    wrapper, gdn = model
    qkvz, ba = gdn.in_proj_qkvz.weight.clone(), gdn.in_proj_ba.weight.clone()
    wrapper.prepare_before_cuda_graph_capture(None)
    fused = gdn._fused_in_proj_weight
    assert fused is not None
    assert fused.shape == (16640, 5120)
    assert gdn.in_proj_ba.weight.shape == (96, 5120)
    assert torch.count_nonzero(fused[16480:]).item() == 0
    assert gdn._fused_in_proj_min_tokens == 256
    assert gdn.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()
    assert gdn.in_proj_ba.weight.data_ptr() == fused[16384:].data_ptr()
    torch.testing.assert_close(gdn.in_proj_qkvz.weight, qkvz, rtol=0, atol=0)
    torch.testing.assert_close(gdn.in_proj_ba.weight, ba, rtol=0, atol=0)
    wrapper.prepare_before_cuda_graph_capture(None)
    assert gdn._fused_in_proj_weight is fused
    gdn.in_proj_ba.weight.add_(0.125)
    torch.testing.assert_close(
        fused[16384:16480], gdn.in_proj_ba.weight, rtol=0, atol=0
    )
    assert torch.count_nonzero(fused[16480:]).item() == 0


def test_small_decode_batches_keep_separate_projections(model):
    wrapper, gdn = model
    wrapper.prepare_before_cuda_graph_capture(None)
    with patch.object(
        qwen3_5,
        "bf16_gemm_dispatch",
        side_effect=AssertionError("unexpected packed GEMM"),
    ):
        for rows in (1, 4, 8, 12, 128, 255):
            x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
            got = gdn._forward_input_proj(x)
            expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
            for actual, reference in zip(got, expected):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [256, 384, 512, 1024])
def test_packed_projection_graph_matches_bf16_reference(model, rows):
    wrapper, gdn = model
    wrapper.prepare_before_cuda_graph_capture(None)
    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            gdn._forward_input_proj(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = gdn._forward_input_proj(x)
    assert actual[1].is_contiguous()
    assert actual[1].shape == (rows, 96)
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
        graph.replay()
        torch.cuda.synchronize()
        for got, reference in zip(actual, expected):
            scale = reference.float().abs().max().clamp_min(1e-6)
            assert (got.float() - reference.float()).abs().max() / scale <= 8e-3


@pytest.mark.parametrize(
    "lora_enabled,tp,hidden", [(True, 1, 5120), (False, 2, 5120), (False, 1, 4096)]
)
def test_unqualified_configuration_keeps_separate_weights(
    model, monkeypatch, lora_enabled, tp, hidden
):
    wrapper, gdn = model
    monkeypatch.setattr(
        qwen3_5,
        "get_lora",
        lambda: SimpleNamespace(enable_lora=lora_enabled, lora_paths=None),
    )
    monkeypatch.setattr(qwen3_5, "get_parallel", lambda: SimpleNamespace(tp_size=tp))
    wrapper.model.config.hidden_size = hidden
    wrapper.prepare_before_cuda_graph_capture(None)
    assert gdn._fused_in_proj_weight is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
