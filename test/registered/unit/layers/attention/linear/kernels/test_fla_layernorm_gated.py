import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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
def test_npu_dispatch_uses_fused_path_when_supported_and_fallback_when_legacy(
    monkeypatch: pytest.MonkeyPatch, norm_before_gate: bool
) -> None:
    import sglang.kernels.ops.attention.fla.layernorm_gated as lg

    torch.manual_seed(0)
    x = torch.randn(4, 16)
    z = torch.randn(2, 2, 16)
    weight = torch.randn(16)
    calls = []

    def fake_layer_norm_fwd(
        inp,
        w,
        b,
        eps,
        z=None,
        group_size=None,
        norm_before_gate=True,
        is_rms_norm=False,
        activation=None,
    ):
        calls.append((z is not None, z.shape if z is not None else None, activation))
        norm = RMSNorm(
            16,
            eps=eps,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            activation=activation or "swish",
            dtype=inp.dtype,
        )
        norm.weight.data.copy_(w)
        return norm.forward_native(inp, z), None, None

    monkeypatch.setattr(lg, "_is_npu", True)
    monkeypatch.setattr(lg, "_layer_norm_fwd", fake_layer_norm_fwd, raising=False)

    expected = RMSNorm(
        16,
        eps=1e-6,
        norm_before_gate=norm_before_gate,
        activation="sigmoid",
        dtype=torch.float32,
    )
    expected.weight.data.copy_(weight)
    ref = expected.forward_native(x, z)

    # New sgl-kernel-npu: fused path receives reshaped 2D z and activation="sigmoid".
    monkeypatch.setattr(
        lg,
        "_NPU_FUSED_GATE_ACTIVATIONS",
        ("swish", "silu", "sigmoid"),
        raising=False,
    )
    fused_out = lg.rms_norm_gated(
        x=x,
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation="sigmoid",
    )
    assert calls[-1] == (True, (4, 16), "sigmoid")
    torch.testing.assert_close(fused_out, ref)

    # "silu" must reach the fused call unchanged (not rewritten to "swish")
    # and produce the same result as "swish".
    silu_out = lg.rms_norm_gated(
        x=x,
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation="silu",
    )
    assert calls[-1] == (True, (4, 16), "silu")
    swish_out = lg.rms_norm_gated(
        x=x,
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation="swish",
    )
    assert calls[-1] == (True, (4, 16), "swish")
    torch.testing.assert_close(silu_out, swish_out)

    # Legacy sgl-kernel-npu: fallback passes z=None and applies sigmoid outside.
    monkeypatch.setattr(
        lg, "_NPU_FUSED_GATE_ACTIVATIONS", ("swish",), raising=False
    )
    legacy_out = lg.rms_norm_gated(
        x=x,
        weight=weight,
        bias=None,
        z=z,
        eps=1e-6,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation="sigmoid",
    )
    assert calls[-1] == (False, None, None)
    torch.testing.assert_close(legacy_out, ref)

    with pytest.raises(AssertionError, match="NPU only supports"):
        lg.rms_norm_gated(
            x=x,
            weight=weight,
            bias=None,
            z=z,
            eps=1e-6,
            norm_before_gate=norm_before_gate,
            is_rms_norm=True,
            activation="gelu",
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
