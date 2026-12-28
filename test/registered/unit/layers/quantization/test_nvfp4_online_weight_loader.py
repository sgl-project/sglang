import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.quantization.nvfp4_online import (
    ModelOptNvFp4OnlineFusedMoEMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _loader(monkeypatch: pytest.MonkeyPatch):
    converted = []

    def quantize(weight: torch.Tensor):
        converted.append(weight.clone())
        return weight.clone(), torch.ones(weight.shape[0], 1), torch.tensor(1.0)

    monkeypatch.setattr(
        ModelOptNvFp4OnlineFusedMoEMethod,
        "_quantize_weight_nvfp4",
        staticmethod(quantize),
    )
    monkeypatch.setattr(
        ModelOptNvFp4OnlineFusedMoEMethod,
        "_should_skip_loaded_expert",
        staticmethod(lambda *args: False),
    )
    layer = SimpleNamespace(
        moe_runner_config=SimpleNamespace(is_gated=True),
        w13_weight_scale=None,
        w2_weight_scale=None,
        w13_weight_scale_2=None,
        w2_weight_scale_2=None,
    )
    loader = ModelOptNvFp4OnlineFusedMoEMethod.get_online_weight_loader(
        layer,
        lambda *args, **kwargs: None,
        layer_log_name="test.experts",
        fp8_dequantizer=None,
    )
    return loader, converted


def test_stacked_checkpoint_tensor_is_converted_one_expert_per_call(
    monkeypatch: pytest.MonkeyPatch,
):
    """A checkpoint that stacks every expert in one tensor (e.g. Qwen3.5) must reach
    this loader one 2D expert per call; _quantize_weight_nvfp4 rejects a stack."""
    loader, converted = _loader(monkeypatch)
    num_experts = 3
    param = torch.nn.Parameter(torch.empty(num_experts, 4, 16), requires_grad=False)
    param.weight_loader = loader
    gate = torch.arange(num_experts * 2 * 16.0).view(num_experts, 2, 16)
    gate = gate.to(torch.bfloat16)
    up = -gate
    for shard_id, stack in (("w1", gate), ("w3", up)):
        FusedMoE.load_stacked_expert_weights(
            param=param,
            loaded_weight=stack,
            weight_name="expert.weight",
            shard_id=shard_id,
        )
    assert [weight.ndim for weight in converted] == [2] * num_experts
    for expert_id in range(num_experts):
        torch.testing.assert_close(
            converted[expert_id], torch.cat([gate[expert_id], up[expert_id]])
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
