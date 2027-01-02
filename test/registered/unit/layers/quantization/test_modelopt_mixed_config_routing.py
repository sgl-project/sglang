# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ModelOpt mixed-precision NVFP4 routed-expert detection."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe import mega_moe
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoEMethod,
    _routed_expert_quant_algos,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "bad_entry",
    [{}, {"quant_algo": None}, {"quant_algo": "  "}, {"quant_algo": 1}, None],
)
def test_routed_expert_quant_algos_preserves_unquantized_entries(bad_entry):
    nvfp4_layers = {
        "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.3.mlp.experts.1.up_proj": {"quant_algo": " nvfp4 "},
        "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "FP8"},
    }
    assert _routed_expert_quant_algos(nvfp4_layers) == {"NVFP4"}
    shared_only = {"model.layers.3.mlp.shared_experts.w1": {"quant_algo": "NVFP4"}}
    assert _routed_expert_quant_algos(shared_only) == set()

    mixed = {**nvfp4_layers, "model.layers.78.mlp.experts.0.gate_proj": bad_entry}
    assert _routed_expert_quant_algos(mixed) == {"NVFP4", ""}
    assert not ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts(
        {"quantized_layers": mixed}, "modelopt_mixed"
    )


def test_has_nvfp4_routed_experts_top_level_sidecar_and_invalid_inputs():
    has_nvfp4 = ModelOptMixedPrecisionConfig.has_nvfp4_routed_experts
    nvfp4_layers = {
        "model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"},
        "model.layers.3.mlp.shared_experts.gate_proj": {"quant_algo": "FP8"},
    }
    sidecar = {"quantization": {"quantized_layers": nvfp4_layers}}

    assert has_nvfp4({"quantized_layers": nvfp4_layers}, "modelopt_mixed") is True
    assert has_nvfp4(sidecar, "modelopt_mixed") is True
    assert has_nvfp4({"quantized_layers": "bad", **sidecar}, "modelopt_mixed") is True
    assert has_nvfp4({"quantized_layers": nvfp4_layers}, "fp8") is False
    assert has_nvfp4(None, "modelopt_mixed") is False  # type: ignore[arg-type]
    assert has_nvfp4({}, "modelopt_mixed") is False
    assert has_nvfp4({"quantized_layers": {}}, "modelopt_mixed") is False
    assert has_nvfp4({"quantization": "invalid"}, "modelopt_mixed") is False
    assert has_nvfp4({"quantized_layers": ["invalid"]}, "modelopt_mixed") is False


def test_build_mega_moe_weights_marks_no_fallback(monkeypatch):
    fake_dg = types.ModuleType("deep_gemm")
    fake_dg_utils = types.ModuleType("deep_gemm.utils")
    fake_dg_math = types.ModuleType("deep_gemm.utils.math")
    fake_dg_math.transform_ue4m3_sf_into_required_layout = lambda sf, n: sf
    fake_dg.transform_weights_for_mega_moe = lambda w13, w2, mma_type: (w13, w2)
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg)
    monkeypatch.setitem(sys.modules, "deep_gemm.utils", fake_dg_utils)
    monkeypatch.setitem(sys.modules, "deep_gemm.utils.math", fake_dg_math)
    monkeypatch.setattr(mega_moe, "check_mega_moe_shapes", lambda **kwargs: None)

    layer = torch.nn.Module()
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.num_local_experts, layer.num_experts, layer.moe_ep_rank = 2, 2, 0
    for name, shape, dtype in (
        ("w13_weight", (2, 16, 16), torch.uint8),
        ("w13_weight_scale", (2, 16, 2), torch.uint8),
        ("w13_weight_scale_2", (2, 2), torch.float32),
        ("w2_weight", (2, 32, 4), torch.uint8),
        ("w2_weight_scale", (2, 32, 1), torch.uint8),
        ("w2_weight_scale_2", (2,), torch.float32),
        ("w2_input_scale", (2,), torch.float32),
    ):
        fn = torch.ones if dtype == torch.float32 else torch.zeros
        layer.register_parameter(
            name, torch.nn.Parameter(fn(shape, dtype=dtype), requires_grad=False)
        )

    method = object.__new__(ModelOptNvFp4FusedMoEMethod)
    method.use_flashinfer_trtllm_weight_layout = False
    method._build_mega_moe_weights(layer)

    assert layer._mega_moe_nvfp4 is True
    assert layer._mega_moe_no_fallback is True
    assert layer._mega_moe_weights_built is True
