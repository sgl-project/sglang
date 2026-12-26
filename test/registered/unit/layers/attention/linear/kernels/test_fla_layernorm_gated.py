import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize("activation", ["swish", "silu", "sigmoid"])
@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_forward_native_gate(activation: str, norm_before_gate: bool) -> None:
    torch.manual_seed(0)
    norm = RMSNorm(
        16,
        dtype=torch.float32,
        activation=activation,
        norm_before_gate=norm_before_gate,
    )
    norm.weight.data.normal_()
    x, z = torch.randn(4, 16), torch.randn(4, 16)

    gate = torch.sigmoid(z) if activation == "sigmoid" else F.silu(z)
    norm_input = x if norm_before_gate else x * gate
    normalized = (
        norm_input
        * torch.rsqrt(norm_input.square().mean(dim=-1, keepdim=True) + norm.eps)
        * norm.weight
    )
    expected = normalized * gate if norm_before_gate else normalized

    actual = norm.forward_native(x, z)
    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected)


def test_forward_native_accepts_strided_three_dimensional_gate() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(16, dtype=torch.float32)
    norm.weight.data.normal_()
    x = torch.randn(6, 16)
    z = torch.randn(2, 3, 32)[..., :16]
    assert not z.is_contiguous()
    gate = F.silu(z).reshape_as(x)
    expected = (
        x
        * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps)
        * norm.weight
        * gate
    )

    torch.testing.assert_close(norm.forward_native(x, z), expected)


def test_forward_native_rejects_broadcast_gate() -> None:
    norm = RMSNorm(16, dtype=torch.float32)
    x = torch.randn(4, 16)
    z = torch.randn(1, 16)

    with pytest.raises(RuntimeError, match="matching shapes"):
        norm.forward_native(x, z)


def test_forward_native_rejects_a_same_size_incompatible_gate() -> None:
    norm = RMSNorm(8, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="matching shapes"):
        norm.forward_native(torch.randn(2, 4, 8), torch.randn(4, 2, 8))


def test_forward_native_rejects_an_unsupported_activation() -> None:
    norm = RMSNorm(8, dtype=torch.float32, activation="gelu")
    with pytest.raises(ValueError, match="Unsupported gated RMSNorm activation"):
        norm.forward_native(torch.randn(2, 8), torch.randn(2, 8))


@pytest.mark.parametrize("norm_before_gate", [False, True])
def test_npu_gate_dispatch(monkeypatch, norm_before_gate):
    import sglang.kernels.ops.attention.fla.layernorm_gated as lg

    x = torch.randn(4, 16)
    z = torch.randn(2, 2, 16)
    weight = torch.randn(16)
    calls = []

    def fused(inp, w, bias, eps, *, z, activation, return_stats, **kwargs):
        assert not return_stats
        calls.append((z.shape, activation))
        norm = RMSNorm(
            16, eps=eps, activation=activation, norm_before_gate=norm_before_gate
        )
        norm.weight.data.copy_(w)
        return norm.forward_native(inp, z), None, None

    monkeypatch.setattr(lg, "_is_npu", True)
    monkeypatch.setattr(lg, "_layer_norm_fwd", fused)

    def run(activation):
        return lg.rms_norm_gated(
            x=x,
            weight=weight,
            bias=None,
            z=z,
            activation=activation,
            is_rms_norm=True,
            norm_before_gate=norm_before_gate,
        )

    torch.testing.assert_close(run("silu"), run("swish"))
    assert calls == [((4, 16), "silu"), ((4, 16), "swish")]
    with pytest.raises(RuntimeError, match="sigmoid gating"):
        run("sigmoid")
    fused.supports_sigmoid_gate = True
    run("sigmoid")
    assert calls[-1] == ((4, 16), "sigmoid")
    with pytest.raises(AssertionError):
        run("gelu")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
