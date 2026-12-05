import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.quantization.unquant import NPUUnquantMoEMethod
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("int8_weights", [False, True])
@pytest.mark.parametrize(
    "backend",
    [MoeA2ABackend.NONE, MoeA2ABackend.DEEPEP, MoeA2ABackend.ASCEND_OPS],
)
def test_ascend_moe_applies_swiglu_limit_before_w2(monkeypatch, int8_weights, backend):
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.layers.moe.moe_runner import ascend

    monkeypatch.setattr(ascend, "get_moe_a2a_backend", lambda: backend)
    if backend != MoeA2ABackend.NONE:
        monkeypatch.setitem(
            sys.modules,
            "sgl_kernel_npu.activation.swiglu_quant",
            SimpleNamespace(swiglu_quant=None),
        )
    method = NPUW8A8Int8MoEMethod if int8_weights else NPUUnquantMoEMethod
    layer = SimpleNamespace(w2_kernel=object.__new__(method))
    runner = ascend.AscendRunnerCore(MoeRunnerConfig(layer=layer, swiglu_limit=2.0))
    assert isinstance(runner.activation, ascend.NPUSwigluWithLimit)

    hidden = torch.tensor([[5, -3, 4, -5]], dtype=torch.bfloat16)
    result, scale = runner.activation._apply_activation(hidden)
    # The positive gate and both up values clip. The negative gate stays -3.
    gate = torch.tensor([[2.0, -3.0]])
    up = torch.tensor([[2.0, -2.0]])
    expected = (gate * gate.sigmoid() * up).to(hidden.dtype)
    assert scale is None
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    control = ascend.AscendRunnerCore(MoeRunnerConfig(layer=layer, swiglu_limit=None))
    unclamped_activation = ascend.NPUSwigluQuant if int8_weights else ascend.NPUSwiglu
    expected_control = (
        unclamped_activation
        if backend == MoeA2ABackend.NONE
        else ascend.NPUSwigluDeepEPKernel
    )
    assert isinstance(control.activation, expected_control)


@pytest.mark.parametrize("int8_weights", [False, True])
def test_ascend_moe_gathers_clamped_features_for_w2(monkeypatch, int8_weights):
    from sglang.srt.hardware_backend.npu.moe import activation
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUW8A8Int8MoEMethod,
    )
    from sglang.srt.layers.moe.moe_runner import ascend

    monkeypatch.setattr(ascend, "get_moe_a2a_backend", lambda: MoeA2ABackend.NONE)
    monkeypatch.setattr(activation, "get_parallel", lambda: SimpleNamespace(tp_size=2))
    method = NPUW8A8Int8MoEMethod if int8_weights else NPUUnquantMoEMethod
    runner = ascend.AscendRunnerCore(
        MoeRunnerConfig(
            layer=SimpleNamespace(w2_kernel=object.__new__(method)),
            swiglu_limit=2.0,
            use_tp_all_gather_activation=True,
        )
    )
    assert isinstance(runner.activation, activation.AllGatherActivationWrapper)
    assert isinstance(runner.activation.inner, activation.NPUSwigluWithLimit)

    hidden = torch.tensor([[6.0, 5.0], [-3.0, -4.0]], dtype=torch.bfloat16)
    gate = torch.tensor([[2.0], [-3.0]])
    up = torch.tensor([[2.0], [-2.0]])
    expected_local = (gate * gate.sigmoid() * up).to(hidden.dtype)
    peer = torch.tensor([[3.0], [0.5]], dtype=hidden.dtype)
    gather_dims = []

    def all_gather(shard, dim):
        torch.testing.assert_close(shard, expected_local, rtol=0, atol=0)
        gather_dims.append(dim)
        return torch.cat((shard, peer), dim=dim)

    monkeypatch.setattr(activation, "tensor_model_parallel_all_gather", all_gather)
    result, scale = runner.activation._apply_activation(hidden)
    assert gather_dims == [-1]
    assert scale is None
    torch.testing.assert_close(
        result, torch.cat((expected_local, peer), dim=-1), rtol=0, atol=0
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
