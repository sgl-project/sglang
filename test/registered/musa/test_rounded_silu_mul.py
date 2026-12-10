import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.activation.activation import (
    silu_and_mul_with_activation_rounding,
    silu_and_mul_with_activation_rounding_,
)
from sglang.test.ci.ci_register import register_musa_ci

register_musa_ci(est_time=20, suite="nightly-test-1-gpu-musa", nightly=True)

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "musa") and torch.musa.is_available()), reason="requires MUSA"
)


def assert_same_bits(actual, expected):
    assert torch.equal(actual.isnan(), expected.isnan())
    finite_or_inf = ~expected.isnan()
    assert torch.equal(
        actual.view(torch.int16)[finite_or_inf],
        expected.view(torch.int16)[finite_or_inf],
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rounded_silu_mul_musa(dtype):
    gate = torch.arange(65536, device="musa", dtype=torch.int32).short().view(dtype)
    for up in (torch.ones_like(gate), gate.roll(17953)):
        x = torch.cat((gate.view(-1, 32), up.view(-1, 32)), dim=1)
        a, b = x.chunk(2, dim=-1)
        for limit in (0.0, 6.3):
            expected = (
                F.silu(a.clamp_max(limit)) * b.clamp(-limit, limit)
                if limit
                else F.silu(a) * b
            )
            # Reuse a non-contiguous slice without overwriting the neighboring values.
            dst = torch.zeros_like(x)
            out = dst[:, 1::2]
            assert_same_bits(
                silu_and_mul_with_activation_rounding(x, out, clamp_limit=limit),
                expected,
            )
            assert not dst[:, ::2].count_nonzero().item()
        expected = F.silu(a) * b
        alias = silu_and_mul_with_activation_rounding_(x)
        assert alias.data_ptr() == x.data_ptr() and alias.stride() == a.stride()
        assert_same_bits(alias, expected)
        assert_same_bits(b.flatten(), up)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("inplace", [False, True])
def test_rounded_silu_mul_graph_replay(dtype, inplace):
    # More than one block per row and a masked tail; replay with fresh data.
    x = torch.randn(3, 2050, device="musa", dtype=dtype)
    gate, up = x.chunk(2, dim=-1)
    op = (
        silu_and_mul_with_activation_rounding_
        if inplace
        else silu_and_mul_with_activation_rounding
    )
    op(x)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = op(x)
    x.copy_(torch.randn_like(x))
    expected = F.silu(gate) * up
    graph.replay()
    assert_same_bits(out, expected)
