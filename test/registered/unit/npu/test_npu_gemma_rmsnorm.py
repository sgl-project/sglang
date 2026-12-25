import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


@pytest.mark.parametrize("hidden_size", [256, 5120, 8192])
@pytest.mark.parametrize(
    ("weight_dtype", "input_dtype"),
    [
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float32, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("with_post_residual", [False, True])
def test_srt_gemma_residual_reuses_precomputed_weight(
    hidden_size, weight_dtype, input_dtype, with_post_residual
):
    from sglang.srt.layers import layernorm as layernorm_module

    layer = layernorm_module.GemmaRMSNorm(hidden_size).to(weight_dtype)
    weight = torch.linspace(-0.5, 0.5, hidden_size, dtype=weight_dtype)
    layer.weight.weight_loader(layer.weight, weight)
    x = torch.randn(2, hidden_size, dtype=input_dtype)
    residual = torch.randn_like(x)
    post_residual = torch.randn_like(x) if with_post_residual else None
    output, residual_sum = torch.empty_like(x), torch.empty_like(x)
    fused_op = MagicMock(return_value=(output, None, residual_sum))

    with patch.object(
        layernorm_module,
        "npu_norm_ops",
        SimpleNamespace(add_rms_norm=fused_op),
        create=True,
    ):
        result = layer.forward_npu(x, residual, post_residual)

    assert result[0] is output
    assert result[1] is residual_sum
    fused_op.assert_called_once()
    actual_residual, actual_x, gamma, eps = fused_op.call_args.args
    assert actual_x is x
    assert eps == layer.variance_epsilon
    if with_post_residual:
        torch.testing.assert_close(actual_residual, residual + post_residual)
    else:
        assert actual_residual is residual
    assert gamma.dtype == input_dtype
    torch.testing.assert_close(gamma, (1.0 + weight).to(input_dtype))
    if weight_dtype == input_dtype:
        assert gamma is layer.gemma_weight


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
