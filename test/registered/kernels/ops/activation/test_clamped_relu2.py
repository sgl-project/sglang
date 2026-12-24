import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=4, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(x, clamp, weights):
    if clamp is not None:
        x = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    out = torch.square(torch.relu(x))
    if weights is not None:
        out = (out.float() * weights[:, None]).to(x.dtype)
    return out


@pytest.mark.parametrize("clamp", [10.0, None])
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("shape", [(1, 1000), (333, 4096), (5, 3)])
def test_clamped_relu2_matches_torch(shape, weighted, clamp):
    from sglang.kernels.ops.activation.clamped_relu2 import clamped_relu2

    torch.manual_seed(0)
    x = (torch.randn(shape, device="cuda") * 30).bfloat16()
    x[0, 0] = float("nan")  # propagates, as through torch.relu
    weights = torch.rand(shape[0], device="cuda") if weighted else None
    out = torch.empty_like(x)
    clamped_relu2(x, clamp, out, weights)
    torch.testing.assert_close(
        out, _reference(x, clamp, weights), atol=0, rtol=1e-2, equal_nan=True
    )


def test_triton_moe_relu2_with_limit_matches_eager():
    """Identity experts: the routed sum is the weighted activation of +x and -x."""
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        fused_experts_impl,
    )
    from sglang.srt.runtime_context import get_context, get_parallel

    limit, dtype = 10.0, torch.bfloat16
    hidden = (torch.arange(-32, 32, device="cuda") * 0.9).to(dtype).repeat(3, 1)
    eye = torch.eye(64, device="cuda", dtype=dtype)
    w1 = torch.stack((eye, -eye))
    w2 = torch.stack((eye, eye))
    ids = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32).repeat(3, 1)
    weights = torch.tensor([[0.25, 0.75]], device="cuda").repeat(3, 1)
    with (
        get_context().override_server_args(enable_deterministic_inference=False),
        get_parallel().override(tp_group=None),
    ):
        actual = fused_experts_impl(
            hidden,
            w1,
            w2,
            weights,
            ids,
            activation="relu2",
            is_gated=False,
            gemm1_limit=limit,
            filter_expert=False,
        )
    expected = (
        _reference(hidden, limit, None).float() * 0.25
        + _reference(-hidden, limit, None).float() * 0.75
    ).to(dtype)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
